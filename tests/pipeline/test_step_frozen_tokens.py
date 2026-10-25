"""``kvt step`` / ``kvt status`` rebuild the DAG with the frozen plan's eval sizes (``kvt.pipeline.dag.nodes``): no
per-eval item lengths or D29 walks for nodes the process does not run, and the same DAG as ``kvt run`` froze."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kvt.evals.lengths as lengths
import kvt.pipeline.steps as steps
from kvt.models.placement import Gpus
from kvt.pipeline import dag as dagmod
from kvt.pipeline.dag import load_context, nodes, plan

ROOT = Path(__file__).resolve().parents[2] / "configs" / "pipelines"
POD = Gpus.parse("8x141")


def _counting(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"eval_tokens": 0, "item_lengths": 0, "pair_items_of": 0}

    def wrap(owner: object, name: str) -> None:
        real = getattr(owner, name)

        def counted(*a: object, **k: object) -> object:
            calls[name] += 1
            return real(*a, **k)

        monkeypatch.setattr(owner, name, counted)

    wrap(dagmod._Builder, "eval_tokens")
    wrap(lengths, "item_lengths")
    wrap(steps, "pair_items_of")
    return calls


@pytest.mark.parametrize("name", ["example", "smoke"])
def test_step_rebuild_takes_eval_sizes_from_the_frozen_plan(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = ROOT / f"{name}.toml"
    full = plan(load_context(path, gpus=POD))
    frozen = json.loads(json.dumps(full.to_json()))          # as read back from runs/<p>/plan.json
    assert any("tokens" in s["args"] for s in frozen["steps"])   # the pipeline has local eval nodes
    calls = _counting(monkeypatch)
    rebuilt = nodes(load_context(path, gpus=POD), frozen)
    assert calls == {"eval_tokens": 0, "item_lengths": 0, "pair_items_of": 0}
    assert json.dumps(rebuilt.to_json(), sort_keys=True) == json.dumps(frozen, sort_keys=True)
    assert rebuilt.sha() == full.sha()
    for k, n in full.steps.items():                           # resources (not in to_json in full) match too
        assert rebuilt.steps[k].res == n.res and rebuilt.steps[k].digest == n.digest


def test_without_a_matching_frozen_plan_the_sizes_are_computed(monkeypatch: pytest.MonkeyPatch) -> None:
    path = ROOT / "example.toml"
    frozen = plan(load_context(path, gpus=POD)).to_json()
    calls = _counting(monkeypatch)
    other = nodes(load_context(path, gpus=Gpus.parse("4x141")), frozen)   # planned for other GPUs: not used
    assert calls["eval_tokens"] > 0
    calls["eval_tokens"] = 0
    plain = nodes(load_context(path, gpus=POD))
    assert calls["eval_tokens"] > 0 and plain.sha() == plan(load_context(path, gpus=POD)).sha()
    assert other.devices != plain.devices
