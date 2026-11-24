from __future__ import annotations

import importlib.util
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

MODULE_PATH = Path(__file__).with_name("local_arm_envelope.py")
SPEC = importlib.util.spec_from_file_location("local_arm_envelope", MODULE_PATH)
assert SPEC and SPEC.loader
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_value_uses_exact_score_join() -> None:
    row = SimpleNamespace(id="item", pass_="first", text="answer", score=None, correct=None)
    rid = f"item|first|{mod.text_sha('answer')}"
    assert mod._value(row, {rid: {"score": "0.125"}}) == Decimal("0.125")
    assert mod._value(row, {}) is None


def test_render_distinguishes_incomplete_from_strict_pass() -> None:
    report = {"evaluations": [{
        "eval_id": "eval", "strict_competitor_status": "incomplete", "target": "0.5", "delta": "0.1",
        "best": {"scored": 9, "total": 10, "score": "0.6", "arm": "arm", "root": "/root", "path": "results/a.jsonl"},
    }]}
    text = mod.render(report)
    assert "eval\tincomplete\t9/10\t0.6\t0.5\t0.1\tarm\t/root/results/a.jsonl" in text


def test_base_paths_excludes_scores_shards_and_appledouble(tmp_path: Path) -> None:
    result = tmp_path / "results" / "eval"
    result.mkdir(parents=True)
    good = result / "base.jsonl"
    good.write_text("")
    (result / "base.shard0.jsonl").write_text("")
    (result / "._base.jsonl").write_text("")
    scores = result / "base.scores"
    scores.mkdir()
    (scores / "score.jsonl").write_text("")
    assert mod._base_paths(tmp_path) == [good]
