# Interface requests from H-evals (phase 2)

Each item says what is needed, why, and the local workaround in place. None blocks the eval code.

## 1. Eval prompt templates in config (DECISIONS #16): accept the `configs/evals/prompts/` table, or move it into `EvalSpec`
**What.** Every prompt text an eval shows the model (context headers, question wrappers, answer cue, option lines,
the think / answer-format instruction, the qonly placeholder) lives in `configs/evals/prompts/templates.toml`, one table
per bench over a `[defaults]` table. `kvt/evals/benches/templates.py` loads it. The resolved table of a bench is hashed
into `Bench.version` (`"v1+<8 hex>"`), which already enters `result_key`, so editing a template re-keys the results.
**Why not in the eval entries.** `EvalSpec` is frozen and `load_evals` rejects unknown keys. Also, templates are mostly
per bench, not per eval: the eval chooses the format (letters / option_nll / chat) and the bench supplies the texts.
**Proposal (lead's choice).** Either (a) keep this layout and add one sentence about it to SCHEMAS.md section 2
(`bench_version` = loader version + templates digest), or (b) add `EvalSpec.prompts: str` (the bench table name),
hashed in `protocol()`.
`configs/evals/prompts/` is a subdirectory, so `load_evals` (which globs only `configs/evals/*.toml`) never reads it.

## 2. `ModelAdapter.dtype` (kvt/models/base.py)
**Why.** A mapped prefix calls `receiver.from_slots(..., dtype=<the receiver's compute dtype>)`. The ABC has no dtype.
**Workaround.** `kvt.evals.arms.adapter_dtype` uses `getattr(adapter, "dtype")` when it is a `torch.dtype`. The GLM
adapter and the FakeAdapter have one. Otherwise it falls back to `model.get_input_embeddings().weight.dtype`.
**Proposed diff.** `dtype: torch.dtype` as a documented attribute of `ModelAdapter`, set in `load`.

## 3. `GenRequest.stop_loops` (same as ifc_F-gen.md #1)
**Workaround.** `kvt.evals.generate.EvalGenRequest(GenRequest)` adds `stop_loops: bool = True`, which F's engines read
through `getattr`. Delete the subclass once the field lands.

## 4. `ChatFormat.split_turn` / `think_markers` (DECISIONS #17)
**Why.** Eval rows' `think_closed` / `think_tokens` should come from `split_turn`. It does not exist yet.
**Workaround.** `kvt.evals.generate._think` reproduces the legacy values exactly: the first `fmt.think_close` in the
decoded text, think tokens = `len(encode(text[:i]))`, unclosed = every generated token, and 0 for formats without a
reasoning block. `extract.final_part` does the same for the answer text. Swap both to `split_turn` when it lands.

## 5. One shared `resolve_thinking(requested, model, backend)` (DECISIONS #23)
**Workaround.** `kvt.evals.protocol.resolve_thinking(spec, model)`:
- toggle models follow the eval;
- a thinking-on eval on a `never` model is refused, and so is a thinking-off eval on an `always` model.

The endpoint side (`thinking_modes`) is F's. Replace this function with the shared one when it exists.

## 6. Data pins for the evals (SCHEMAS.md section 13; agents J and K, pod_setup)
The loaders read only hot data pins and never fetch:
- `data/eval-raw/`: the old `$HF_HOME/kvt-raw` layout. It holds `bamboo/<rev>/`, `longbench2/<rev>/data.json`, `reason/<repo>/<rev12>/` (ZebraLogic, MATH-500), `qmsum/83d7768c1f2b/` (release + manifest), `deveval/deveval-eval-v1.json`, `bcb/bcb-eval-v1.json` and `taskdata/<bench>-v1.json`.
- `data/eval-hf-datasets/`: the `datasets` cache for HellaSwag, PIQA, ARC, QuALITY, and the ContractNLI / LongHealth parquet.

Please:
- declare both pins;
- have `kvt migrate` copy the old `kvt-raw` and datasets caches into them;
- have the restore step fetch them for eval steps.

The filter tokenizer (`qwen3-1.7b` tokenizer files) must also be present in that model's weights cache on every pod
(critic #13). `run_eval` loads it with `registry.load_tokenizer`.

## 7. `ResultRow.gen_ids` on generate rows over task splits (SCHEMAS.md section 3)
SCHEMAS says `gen_ids` appear only on traces rows. But `SftControl.target = "eval_rows"` trains on a generate eval's
rows on `task_train` / `task_val` "as generated". So generate rows on task items keep `gen_ids` too. Eval-set rows
never do. Please amend the sentence.

## 8. Signatures that phase 3 calls (my files; listed so the DAG / steps agent knows)
- `resolve_arms(pair, spec, *, maps: {name: ArtifactRef(key, digest)}, controls: {...}, endpoints, evals)`.
  - The stub took digests only. `ArmId` also needs the map / control directory key, the native backends need the
    endpoints, and the own-task rule needs the eval registry.
- `run_eval(spec, arm, pair, *, n, items, shard, n_shards, speed, code_commit="unknown", devices=None)`.
  - The step passes the code commit for the header. `devices` overrides placements (CPU).
- Traces readers for G / E:
  - `kvt.evals.traces.load_traces(spec, receiver, part, *, n)`: looped rows dropped, a missing row raises;
  - `load_target_rows(spec, receiver, part, *, n)`: generate rows with the retry merged (SFT `eval_rows`).

## 9. Own-task rule (P2-patch judgment call 12 / DECISIONS #21)
Implemented in `kvt.evals.arms`. A task-specific arm runs only on evals with the same bench and the same thinking flag.
- Maps: the trace stage-2 data's `traces_eval`. A stage-1-only task map takes the bench's single traces eval.
- A+LoRA: its `data.traces_eval`.
- A+FT: its `prompts_eval`.

There is no per-pair override knob. Add one to `EvalSelection` if you want one.
