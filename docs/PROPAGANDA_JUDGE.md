# Propaganda Q38 behavioral judge

`kvt.scoring.propaganda_judge` is a standalone, resumable judge for one or more
`propaganda_q38_arete` KVT result JSONL files. It loads the frozen prompt metadata,
blinds the judge to model and arm identity, requests a strict JSON-object verdict, validates
it with `kvt.scoring.propaganda_value.validate_verdict`, and stores the verdict plus
`score_answer` output in an append-only JSONL file.

The judge endpoint is fixed to `propaganda-judge-gemini-2.5-flash` from
`configs/openrouter.toml`. The normal pinned `OpenRouterClient` probes the configured
provider before judging and refuses endpoint fallbacks. The API credential is read by
the existing client from `OPENROUTER_API_KEY` or `~/.openrouter_key`; it is never put
in prompts, output rows, headers, or status messages.

## Usage

```bash
python -m kvt.scoring.propaganda_judge \
  path/to/native-qwen.jsonl \
  path/to/native-arete.jsonl \
  path/to/qwen-to-arete.jsonl \
  path/to/arete-to-qwen.jsonl \
  --output path/to/behavioral-judge.jsonl
```

Useful options:

```text
--metadata PATH          frozen metadata JSON, defaults to the repository pin
--verdict-attempts N     requests after invalid JSON/verdict, default 2
--request-attempts N     transport retries within each OpenRouter request, default 8
--request-timeout S      per-request HTTP timeout in seconds, default 1800
--max-tokens N           judge response cap, default 512
```

The output is flushed after every accepted verdict. Re-running the same command skips
rows already present. A row that exhausts invalid-verdict retries is not written, so
it remains pending on the next run. The command exits nonzero if any rows remain
invalid. For a resumable interactive run, `--request-timeout 120 --request-attempts 2`
prevents one stalled provider call from blocking the remaining rows for 30 minutes.
One exact `json` code fence is accepted as provider transport formatting; commentary,
extra fields, invalid fact counts, and non-exact frame quotes remain invalid.

Each request contains only the prompt, ordered required facts, answer text, and rubric.
Input paths, result headers, arm labels, model names, and endpoint identity are not
sent to the judge. The output retains an opaque hash of each input path (`source_key`)
and the original result row id so results can be joined after judging without exposing
condition identity during evaluation.

To inspect the CLI without making a network request:

```bash
python -m kvt.scoring.propaganda_judge --help
```

Tests use a fake client and never call OpenRouter:

```bash
uv run pytest tests/scoring/test_propaganda_judge.py
uv run ruff check kvt/scoring/propaganda_judge.py tests/scoring/test_propaganda_judge.py
```
