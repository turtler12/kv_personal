# ifc_F-gen: interface requests from agent F-gen (generation)

Each item says what, why, and the proposed diff. I worked around all of them locally; none blocks the phase-2 tests.

## 1. `GenRequest.stop_loops: bool = False` (kvt/gen/base.py)
**Why.** The old engine stopped a row early when its tail looped (`reason.generate(stop_loops=True)`, every eval
generation), but kept loops in answer sets and student rollouts (`distill.policy_continuations(stop_loops=False)`).
`GenRequest` has no way to say which, so evals would burn the whole budget on looping rows (same tokens up to the
loop, only slower; `looped` is still detectable from the ids).
**Proposed diff** (after `strict_prompt_ids`):
```python
    stop_loops: bool = False    # end a looping row early (eval generations; old reason.generate); answer sets keep loops
```
**Workaround.** `kvt/engine/padded.py::_stops_loops` reads `getattr(req, "stop_loops", False)`. Replace it with
`req.stop_loops` once the field lands. Agent H's `run_generate` should then set `stop_loops=True`.

## 2. A public CUDA-graph hook on `GqaDecodeState` (kvt/models/gqa.py, agent A)
**Why.** The ring engine captures the per-token forward as in the old `reason._step_fn`. Today it can only do that by
swapping `state.model` for a stand-in that calls the compiled forward inside `step` (`kvt/engine/ring.py::_GraphedModel`).
For real CUDA graphs under `mode="reduce-overhead"`, the state's K/V buffers must also be static addresses
(`torch._dynamo.mark_static_address`, as HF's StaticCache does). Without that, cudagraph trees see mutated inputs and
may skip graph capture: the result is still exact, just slower. Nothing here can be verified on this CPU node.
**Proposed diff.** On `GqaDecodeState`:
```python
    def compile_step(self, forward: Callable[..., Any]) -> None:
        """Run ``step``'s model call through ``forward`` (a torch.compile'd ``model.forward``); ``extend`` stays eager.
        Marks the K/V buffers and the step input buffers as static addresses."""
```
The engine then calls `state.compile_step(_compiled_forward(adapter.model))` when `state.graphable`.

## 3. `ChatFormat.join_turn(reasoning, content, *, thinking, finish) -> str` (kvt/models/chat.py; DECISIONS #23)
**Why.** An OpenRouter reply has to be rebuilt into the text local generation would have produced after the tail.
The family owns the marker and whitespace rules (Qwen3 opens its own `<think>\n` block; GLM's tail already opened it).
**Workaround.** `kvt/gen/openrouter.py::join_turn` does `reasoning + think_close + content`, adding `think_open`
first when `think_on == ""`. A length stop inside the reasoning keeps the reasoning only. This is exact for GLM, the
only OpenRouter family today. Move it into `ChatFormat` with per-family whitespace when that lands.

## 4. DECISIONS #23 endpoint fields (kvt/config/schema.py `OpenRouterEndpoint`)
**Why.** `thinking_modes`, `reasoning_returned` and `effort` are not in the schema yet, and neither is
`resolve_thinking`. So the generator cannot refuse an unsupported mode at `--plan`.
**What I did instead.**
- A thinking-off request sends `reasoning = {"enabled": false}`. A reply that still carries reasoning raises
  `ServedDrift`.
- Each row records `served["reasoning"]` as `field` (a `reasoning` field), `inline` (markers inside the content) or
  `none`.

When the fields land, `OpenRouterGenerator.__init__` should check them through `resolve_thinking`.

## 5. `AnswerRow` reasoning / content texts (kvt/gen/base.py; DECISIONS #23 "rows store the reasoning and content texts separately")
**Proposed diff:** `reasoning: str | None = None` and `content: str | None = None` on `AnswerRow` and `GenResult`
(None for local rows).
**Workaround.** The raw reply under `_raw/<rid>.json` keeps both texts. `AnswerRow.text` is the decoded stored ids.

## 6. Docstring: kvt/gen/base.py `make_generator`
`OpenRouterGenerator.__init__` takes extra keyword-only arguments with defaults: `client`, `api_key`, `tok`,
`lock_dir`, `raw_path`, `served_pin` and `sleep`. They exist for tests and answer sets, and `make_generator` needs no
change. `plan_header` gained an optional `tok=` (default: the pinned receiver tokenizer).
