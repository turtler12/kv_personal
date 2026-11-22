from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from kvt.config.load import load_evals, load_pipeline

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = ROOT / "campaigns/frozen_scoring_parity_20261122"


def test_manifest_matches_resolved_eval_populations() -> None:
    manifest = json.loads((CAMPAIGN / "manifest.json").read_text())
    evals = load_evals().evals
    assert set(manifest["datasets"]) == {k.removesuffix("@off") for k in evals if k.startswith("parity_")}
    for name, row in manifest["datasets"].items():
        assert evals[name + "@off"].n == row["n"]
        assert row["revision"]


def test_pipeline_is_local_mapped_vs_receiver_native() -> None:
    path = ROOT / "configs/pipelines/qwen3.5-4b-q38-frozen-parity-20261122.toml"
    pipe = load_pipeline(path)
    assert pipe.allow_paid is False
    assert pipe.think == ("off",)
    assert len(pipe.jobs) == 1
    assert pipe.jobs[0].arms == ("map:sup1k_s2_tok", "native:receiver")


def test_prompt_digest_is_stable_and_sensitive() -> None:
    spec = importlib.util.spec_from_file_location("materialize_lock", CAMPAIGN / "materialize_lock.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Item:
        context = "ctx"
        question = "q"
        options = ("a", "b")
        history = ()

    first = module.digest(Item())
    assert len(first) == 64
    Item.question = "changed"
    assert module.digest(Item()) != first
