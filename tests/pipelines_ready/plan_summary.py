"""Summarise the planned DAG of each ready pipeline (``python tests/pipelines_ready/plan_summary.py [names...]``):
steps per (kind, phase), GPUs per step, the steps that name an OpenRouter backend or a judge scorer (their scores
included), and the plan issues. docs/RUN.md's step counts come from this output; it plans on CPU, no network."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from kvt.pipeline.dag import load_context, plan

ROOT = Path(__file__).resolve().parents[2]
READY = ("ladder-qwen1.7b", "mistral", "glm", "qwen8b-task")


def summary(name: str) -> list[str]:
    dag = plan(load_context(ROOT / "configs" / "pipelines" / f"{name}.toml"))
    kinds: Counter[tuple[str, str, int]] = Counter()
    for k, n in dag.steps.items():
        kinds[(k.kind, n.phase or "-", n.res.gpus)] += 1
    out = [f"== {name}: {len(dag.steps)} steps, {len(dag.errors())} errors"]
    out += [f"  {kind:10s} {phase:6s} gpus={g}  x{c}" for (kind, phase, g), c in sorted(kinds.items())]
    paid = [n.label for n in dag.steps.values() if "openrouter" in str(n.spec.args) or "judge" in n.label]
    out.append(f"  OpenRouter steps: {len(paid)}")
    out += [f"    {p}" for p in paid]
    out += [f"  {i}" for i in dag.issues]
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or READY:
        print("\n".join(summary(name)), flush=True)
