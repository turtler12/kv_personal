# KV Cache Transfer Research

Standalone home for the KV-cache research extracted from
[TrustRouter](https://github.com/TrustAI-Inc/trustrouter) at commit
`977c88a574c5f69522e9ede1847453274dd31bf4`.

This folder contains the retained research track: plans and runbooks, Qwen3
transfer configurations, deterministic and real-checkpoint implementations,
tests, raw results, reports, generated graph data, PNG/SVG figures, and the
isolated CUDA environment definition.

## Research progress and retained results

Before a new experiment, read [Experiment progress](docs/EXPERIMENT_PROGRESS.md).
It links measured results, intermediate failures, evidence files and the next
unresolved questions across the research campaigns. The [surviving-file inventory](results/research-memory-20261014/README.md)
distinguishes Git-tracked evidence from local bulk artifacts and records the
October 14 GPU cleanup boundary.

## Layout

- `research/router/research/`: deterministic probe, economics calculator, and real-model transfer implementation
- `research/tests/`: implementation test suite
- `research/kv-transfer/`: pinned CUDA environment and bootstrap script
- `configs/kv-transfer/`: experiment configurations
- `docs/`: research design, economics, and execution runbook
- `results/`: retained experiment outputs, reports, raw data, and figures
- `tests/`: graph-generation tests

## Quick start

From this directory:

```bash
uv sync --project research/kv-transfer --locked
export PYTHONPATH="$PWD/research${PYTHONPATH:+:$PYTHONPATH}"
uv run --project research/kv-transfer --locked \
  python -m pytest research/tests tests/test_generate_kv_transfer_graphs.py
```

Run the deterministic probe or economics calculator:

```bash
uv run --project research/kv-transfer --locked \
  python -m router.research.kv_transfer --json
uv run --project research/kv-transfer --locked \
  python -m router.research.kv_transfer_economics --tokens 100000 --json
```

For the real-checkpoint CUDA workflow, start with
[`docs/kv-transfer-poc-runbook.md`](docs/kv-transfer-poc-runbook.md). The moved
`.venv` is retained for local continuity, but `uv sync` should be run after a
move because virtual environments are not guaranteed to be relocatable.
