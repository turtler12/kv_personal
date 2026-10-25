# STARTUP — kvt in ten minutes

**What it is.** `kvt` transfers a KV cache between two different LLMs: the SOURCE model prefills a document, a map
turns its cache into the RECEIVER's cache, and the receiver answers from it without reading the document itself. A map
is fitted in two stages: stage 1 = a closed-form ridge from the source's KV at nearby relative depths (plus exact
token-identity features) to the receiver's KV; stage 2 = a low-rank adapter trained by KL to the receiver's own
answers. The canonical recipe and why: `docs/CANONICAL_RECIPE.md`; rules for agents: `CLAUDE.md`.

## Configs (everything is a file)

| file | holds |
|---|---|
| `configs/models/<m>.toml` | one model: HF pin, adapter (`gqa`, `qwen3_5`, `mla_dsa`), tokenizer, chat format, window, sampling |
| `configs/pairs/<src>__<rcv>.toml` | one pair: backends, `[data]` (its own pool + self-study set, required), `map_override` |
| `configs/methods/*.toml` | method presets (`kvlingo`, `ridge`, ...); `configs/recipes.toml` names map / control recipes on them |
| `configs/evals/*.toml` | datasets x thinking modes (`<dataset>@off|on`) and suites (`screen8`, `core13`, ...) |
| `configs/pipelines/<p>.toml` | jobs (pair + maps + evals + arms) and plots: what a run does |

Look at configs: `python -m kvt list pairs`, `python -m kvt show pairs qwen3-1.7b__qwen3-8b` (one resolved config
as JSON; `show methods kvlingo` keeps the `"{pool}"` / `"{prompts}"` slots a pair fills).

## Plan and run a pipeline

```
source scripts/env.sh                                   # on a pod: KVT_HOT / KVT_DURABLE, venv, HF caches
python -m kvt run configs/pipelines/archive/ladder-qwen1.7b.toml --plan     # the DAG and every plan error; nothing runs
python -m kvt run configs/pipelines/archive/ladder-qwen1.7b.toml            # run (resumable; each step keyed by its inputs)
python -m kvt status configs/pipelines/archive/ladder-qwen1.7b.toml         # what runs, what is done
```
A fresh pod: `bash /root/kvc/scripts/pod_setup.sh configs/pipelines/<p>.toml` (venv, weights, data, plan, runner), or
from the lead VM `bash scripts/pod.sh <pod> setup configs/pipelines/<p>.toml`.
To iterate, edit the pipeline's `evals` / `think` / `pass` and `--replan` (docs/RUN.md). A plan refuses data counted
with another tokenizer than the pair's (decision 4), so a new pair first needs its own pool and self-study pins
(docs/DATA.md, docs/MIGRATION.md).

## Simplest tests (CPU)

```
python -m pytest tests/config -q                        # configs load, recipes resolve, keys stable, data guard
python -m pytest tests/stage1/test_token_features.py -q # token features == an explicit float64 ridge (toy GQA pair)
python -m pytest tests/pipelines_ready -q               # the ready pipelines plan cleanly (tokenizers cached)
python -m pytest tests -q                               # everything (~45 min on a pod; GPU-free)
```
From the lead VM, run them on a pod with `scratchpads/cleanup/podtest.sh <id> <pytest command>`. Tests that read
real pins run when `KVT_TEST_REAL_HOT` names a hot root holding them (e.g. the pod's `/root/kvt`), else they skip.
