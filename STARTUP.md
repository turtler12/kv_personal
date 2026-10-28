# STARTUP — kvt in ten minutes

**What it is.** `kvt` transfers a KV cache between two different LLMs: the SOURCE model prefills a document, a map
turns its cache into the RECEIVER's cache, and the receiver answers from it without reading the document. A map is
fitted in two stages: stage 1 = a closed-form ridge from the source's KV at nearby relative depths plus token-identity
features to the receiver's KV; stage 2 = a low-rank adapter trained by KL to the receiver's own answers. Methods:
`METHODS.md`; the canonical recipe + decision log: `docs/CANONICAL_RECIPE.md`; rules for agents: `CLAUDE.md`.

## Configs (everything is a file)

| file | holds |
|---|---|
| `configs/models/<m>.toml` | one model: HF pin, adapter (`gqa`, `qwen3_5`, `mla_dsa`, `gemma4`, `dsv4`), tokenizer, chat format, window, sampling |
| `configs/pairs/<src>__<rcv>.toml` | one pair: backends, `[data]` (its own pool + self-study set), `map_override` |
| `configs/methods/*.toml` | method presets (`kvlingo`, `kvlingo-32k`, `kvlingo-task`, ...) |
| `configs/recipes.toml` | named map / control recipes on the presets (`sup1k_tok`, ...) |
| `configs/evals/*.toml` | datasets x thinking modes (`<dataset>@off\|on`) and suites (`screen9`, ...): `BENCHMARKS.md` |
| `configs/pipelines/<p>.toml` | an experiment: jobs (pair + maps + evals + arms) and plots (`example.toml`) |
| `configs/globals.toml` | shared rules (doc selection, fit, stage 2, evals, plots, runner sizes) |

Look at configs: `python -m kvt list pairs`, `python -m kvt show pairs qwen3-1.7b__qwen3-8b` (resolved JSON),
`python -m kvt show pipelines example` (config + plan).

## Run a pipeline

From the lead VM: `scripts/pod.sh <pod> setup|deploy|up|stop|status|logs|plots ...` and
`python3 scripts/board.py --watch 60`. On a pod (`source scripts/env.sh`):
```
python -m kvt run configs/pipelines/example.toml --plan    # the DAG and every plan error; nothing runs
python -m kvt up configs/pipelines/example.toml            # runner detached (resumable; each step keyed by its inputs)
python -m kvt status configs/pipelines/example.toml        # what runs, what is done, eval x arm table
```
To iterate, edit the pipeline's `evals` / `think` / `pass` / maps and `up` again. Details: `docs/RUN.md`. A new pair
first needs its own pool and self-study pins (`docs/DATA.md`); multi-GPU layouts: `docs/TP.md`.

## Tests (CPU)
```
python -m pytest tests/config -q            # configs load, recipes resolve, keys stable, data guard
python -m pytest tests/pipelines_ready -q   # the production pipelines plan cleanly
python -m pytest tests -q -n 16             # everything (GPU-free)
```
No heavy Python on the lead VM: run tests on a pod with `bash scripts/podtest.sh <id> python -m pytest <paths> -n 16`
(syncs this working tree, GPUs hidden). Tests that read real pins run when `KVT_TEST_REAL_HOT` names a hot root.
