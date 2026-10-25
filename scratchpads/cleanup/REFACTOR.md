# Refactor pass (after phase 2): who fixes what

Sources of required changes. Read the parts for your files.
- `DECISIONS.md` #15–#39 (binding; the newest item wins where two conflict).
- `critic2.md`: the review of the wave-1 code.
- `extensibility_critic.md`: the A1 list (must fix) and the A2 items named below.
- `rope_audit.md`: the B1/B2/R1–R6 fixes and the section-4 self-check.
- `hidden_constants.md`: every row whose new status is HIDDEN in your files becomes a config field (hashed, no default, set in presets), a pin-provenance field, a `[speed]` knob, or a documented constant. Section 3 lists the schema additions.
- `ifc_*.md` (not `.done`): interface requests from phase-2 agents. Resolve the ones addressed to your files, then rename each handled file to `*.done.md`. Only the R1 agents rename.
- `p2_reports.md`: what each phase-2 agent built, plus their judgment calls.

Principles:
- One clean rule per behaviour. No legacy switches; legacy differences go into legacy map/result notes (#35).
- Model-family differences live only in `kvt/models/`. Think/answer splitting only in `ChatFormat` (#17). Thinking resolution only in `resolve_thinking` (#23).
- Registries instead of closed switches where the extensibility critic asks: loss terms, adapters, stoppers, data kinds, doc sources, benches, scorers, step kinds.

## Wave R1 (parallel; frozen-core owners; R2 waits for both)
- **R1-config** owns:
  - `kvt/config/{schema,load,keys}.py` and a new `kvt/config/validate.py`;
  - `kvt/paths.py`, `kvt/scoring/base.py`;
  - `configs/**`, except the prompt templates inside `configs/evals/*.toml`, which R2-evals fills in;
  - `scratchpads/cleanup/SCHEMAS.md`, `tests/config/`, `tests/ifc/`.
- **R1-models** owns:
  - `kvt/models/{base,chat,rope,placement,registry}.py` and a new `kvt/models/thinking.py`;
  - the base files `kvt/{methods,evals,data,train,gen,pipeline,engine}/base.py` and `kvt/maps/artifact.py`;
  - a new `kvt/maps/bridge.py` (the one "to_slots → apply → from_slots" helper);
  - `tests/models/`, `tests/contract/`, `tests/maps/`.

Field names both R1 agents must use exactly:
- `OpenRouterEndpoint.thinking_modes: tuple[Literal["on","off"], ...]`
- `OpenRouterEndpoint.reasoning_returned: Literal["full","summary","none"]`
- `OpenRouterEndpoint.effort: str | None`
- `ContinuationConfig.supervise: Literal["think","answer","both"]`
- `ContinuationConfig.window: Literal["turn_prefix","span"]`
- `ContinuationConfig.supervise_question: bool`
- `ContinuationConfig.on_unclosed: Literal["drop","error"]`
- `AttnCalibConfig.queries: Literal["native","supervised"]`
- `SelfStudyData.over_cap` is dropped: there is one clean rule, `skip`, recorded.
- `DocSetConfig.eligibility` is dropped: own tokenizer only.
- `ModelSpec.context_max` = the real window (#32).
- `TurnSpans(think: slice, answer: slice, closed: bool)`
- `ChatFormat.split_turn(turn_ids, *, thinking: bool) -> TurnSpans`
- `ChatFormat.join_turn(reasoning: str, content: str, *, thinking: bool) -> str`
- `ChatFormat.strip_think(text: str, *, thinking: bool) -> str`
- `ChatFormat.think_marker_ids(tok) -> tuple[tuple[int,...], tuple[int,...]] | None`
- `resolve_thinking(requested: bool | None, model: ModelSpec, backend: BackendId | None, endpoint: OpenRouterEndpoint | None) -> bool` (raises `ThinkingUnsupported`)
- `Example.loss_rows: tuple[int, int] | tuple[bool, ...]` (pick one and document it) and `Example.source_prefix`
- `ModelAdapter.dtype`, `ModelAdapter.to_slots(cache, *, stride=1, positions=None)`, `ModelAdapter.rope_selfcheck()`
- `placement.free_bytes(device) -> int`

## Wave R2 (parallel module owners; each also owns its `tests/<area>/`)
| agent | files | main items |
|---|---|---|
| R2-gqa | `models/gqa.py`, `models/fp8_dequant.py` | #24 B1 (strip in fp32 then round), B2 positions, R2 inv_freq from the model's rotary class, R3 `rope_selfcheck`; `graphs=False` for MoE (critic2 #5); the GqaDecodeState static-buffer hook for CUDA graphs (critic2 #5, F ifc); `dtype` |
| R2-mla | `models/{mla_dsa,mla_absorb,fp8_grad}.py` | GPU finding (4090 pod, fp8-capable): `tests/models_mla/test_mla_fp8.py::test_fp8_input_grads_through_the_model` fails, greatest rel diff 3.7e-4 vs rtol 1e-4. The backward runs in bf16 by default, so set a tolerance that matches the backward dtype (float noise), or compare at fp32 backward. B2 positions, R3 self-check, R5 `rope_interleave`; `dtype`; absorbed decode on Flash (flag only) |
| R2-stage1 | `stats/*`, `methods/{ridge,select_k,nrmse,reldepth_ridge,topk_ridge,recolor,rwridge}.py` | select_k = lowest held-out NLL, then smaller k (#36); no double prefill (critic2 #7); capture auto docs-per-forward (critic2 #6); hidden constants (SOLVE_DTYPE etc.); use `maps/bridge.py`; stats_key inputs (ext A1 #11) |
| R2-stage2 | `maps/trainable.py`, `train/*`, `methods/{kl_distill,attn_calib}.py`, `controls/finetune.py` | loss mask from `Example` only; loss-term / adapter / stopper registries (ext A1 #1, A2 #8–10); `HeldoutConfig` (ext A1 #2); `queries` (#37); controls honour `supervise`; rollouts saved in chunks (critic2 #9); `free_bytes`; `bridge.py`; teacher memo keyed by loss positions (ext A1 #5) |
| R2-data | `data/*` | prompt-set TOML assembly, with a byte-equality test against `~/kvt_data_ref/kvt/reasoning_corpus/generic-selfstudy-v1.jsonl` (#16); own-tokenizer eligibility (#34); over-cap = skip (#35); loss_rows via `split_turn`, traces off-by-one pinned (#39); DocSource + DATA_KINDS registries (ext A1 #19, A2 #16); pin provenance blocks |
| R2-gen | `engine/*`, `gen/*` | use `split_turn` / `join_turn` / `resolve_thinking`; endpoint thinking fields + served-mode drift (#23); one thinking resolver (critic2 #7); hidden constants (REASK_*) |
| R2-evals | `evals/*`, prompt templates in `configs/evals/*.toml` | choice boundary forward, not per-option prefix copies (critic2 #4); prompt templates / instructions visible in config (#16, ext A1 #8); `Bench.extract` on stripped text (ext A1 #7); hidden constants (QMSUM_MAX_TOKENS, LENGTH_RULE_HEAD, ...); filter-tokenizer pin; bench registry |
| R2-score | `scoring/*` (not `base.py`), `analysis/*` | plot: all items per arm, tiny `n=` labels, paired stats on common items (#38); `strip_think` via ChatFormat; harness lock sha16 + a mixed lock refuses that group only; scorer registry decorators |
| R2-pipeline | `pipeline/*`, `store/{sync,writer,atomic,rowlog,checkpoint}.py`, `scripts/*`, `kvt/cli.py` | logical step ids + frozen plan.json (ext A1 #13); STEP_KINDS + `kvt step` (ext A1 #20); shard steps (critic2 #6); `stop_after_screen`; resume rels + push never truncates (ext A1 #14); weights step (ext A1 #23); `kvt list/show`; trace budget check uses equality (critic2 #10) |
| R2-migrate | `migrate/*` | legacy maps under `maps/legacy/<pair>/<id>/` + LEGACY.md (#35); drop the FineWeb-based generic bars (#29); plot gate adapted to #38; GLM moments converter |
| R2-guards | `tests/guards/` | AST test: no module-level numeric constants in `kvt/` outside an allowlist (#33); grep gates: think markers only in `models/chat.py`, `KVT_` only in `paths.py`, no model names outside `models/`, no cache deepcopy outside `models/`; every registry ↔ schema union ↔ preset bijection (ext A2 #11) |
