# Expanded API benchmark runner

`run_api_bench.py` evaluates the configured frozen items for:

`hellaswag, piqa, contractnli, bamboo, longhealth, qmsum, bcb, gsminf, longreason, docmath`

It sends OpenAI-compatible `POST /chat/completions` requests, appends every result to a checkpoint JSONL, resumes by `(task, item_id, variant, model)`, and appends a summary after each eval.

The mapped defaults target the validated generic Qwen tunnel at `http://127.0.0.1:24110/v1`, model id `qwen3.8-27b-prefill`. The service maps Qwen3.5-4B prefill into Qwen3.8-27B (`map_digest=3b5ecb09a147fd9b`), runs thinking-off with a serialized lock, and reports `prefill.mapped=true`. It is not the tau2 service.

Example pilot only:

```bash
python -m campaigns.expanded_api_bench_20261112.run_api_bench \
  --task-set pilot --stage P0 --tasks arc_chat,contractnli,bamboo \
  --variant mapped \
  --model qwen3.8-27b-prefill \
  --base-url http://127.0.0.1:24110/v1 \
  --api-key-env OPENAI_API_KEY \
  --n 20 --pilot-n 5 \
  --budget contractnli=512 \
  --early-stop-threshold 0.25 \
  --checkpoint reports/expanded-api/mapped.jsonl
```

Use a separate checkpoint and `--variant native` for the native model endpoint. `--eval-n TASK=N` overrides item counts and `--budget TASK=TOKENS` overrides the configured first-pass generation budget. Task selection always follows the campaign's fixed order.

The validated mapped service caps context at 32,768 tokens and completion at 1,024 tokens. The runner therefore caps larger configured budgets at 1,024 by default and records `budget_constrained=true`. It preflights context with a configurable chars/token estimate and checkpoints oversized rows as `blocked_context` instead of calling the endpoint. Reasoning evals whose canonical decode budget is 16,384 are consequently constrained API variants, not canonical full-budget runs.

`--task-set requested` preserves the originally requested ten names and frozen item IDs. HellaSwag and PIQA are explicitly checkpointed as `blocked_incompatible` because their canonical metric requires option logprobs. `--task-set pilot` selects the executable 32k/1024 campaign set: `arc_chat, contractnli, bamboo, longhealth, qmsum, cowtext, humaneval, mbpp, ruler_vt, locomo`. P0/P1/P2 is recorded in every row. API `prefill` metadata is retained verbatim so mapped evidence such as `prefill.mapped=true` survives checkpointing.

## Scoring notes

- Letter tasks, GSM-Infinite, and DocMath are scored locally with repository-compatible extraction.
- HellaSwag and PIQA are configured for local option-NLL, which portable chat APIs do not expose. The runner preserves their frozen prompt/options but asks for a generated answer letter and reports exact-letter accuracy. This is an API adaptation, not the canonical option-NLL metric.
- QMSum generation is checkpointed, but its paid external `qmsum_judge` is not invoked. Its score remains `null` with `pending_external:qmsum_judge`.
- BigCodeBench generation is checkpointed, but its isolated execution harness is not invoked. Its score remains `null` with `pending_external:bcb harness`.
