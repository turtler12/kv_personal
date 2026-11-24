from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import materialize_bcb_ast_hybrid as tool
from kvt.store.rowlog import read_rowlog


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path, tuple[str, ...]]:
    ids = tuple(f"BigCodeBench/{index}" for index in range(100))
    paths = []
    keys = ("a" * 16, "b" * 16)
    for label, key in zip(("a", "b"), keys, strict=True):
        path = tmp_path / f"{key}.jsonl"
        header = {"header": {
            "format": "kvt-results-v1", "result_key": key, "eval_id": tool.EXPECTED_EVAL,
            "arm_label": f"map:{label}", "arm": {"kind": "mapped"}, "notes": [],
        }}
        data = bytearray(_line(header))
        for index, item_id in enumerate(ids + (("BigCodeBench/extra",) if label == "a" else ())):
            text = "```python\ndef task_func():\n    return 1\n```"
            if index == 7 and label == "a":
                text = "```python\ndef task_func(:\n```"
            if index == 8:
                text = "```python\ndef task_func(:\n```"
            row = {
                "id": item_id, "doc": "document:test", "arm": f"map:{label}", "pred": None,
                "gold": None, "correct": None, "score": None, "finish": "stop", "looped": False,
                "think_closed": False, "think_tokens": 1, "gen_tokens": 1, "prompt_tokens": 1,
                "context_tokens": 1, "max_new": 1, "text": text, "gen_ids": None, "option_nll": None,
                "option_mass": None, "sampler": "test", "served": None, "pass": "first",
                "rid": f"{item_id}|first",
            }
            data.extend(_line(row))
        path.write_bytes(data)
        paths.append(path)
    expected = {
        label: (key, hashlib.sha256(path.read_bytes()).hexdigest())
        for label, key, path in zip(("a", "b"), keys, paths, strict=True)
    }
    monkeypatch.setattr(tool, "EXPECTED_SOURCES", expected)
    lock = tmp_path / "item-lock.json"
    lock.write_text(json.dumps({
        "schema_version": 2,
        "evals": {tool.EXPECTED_EVAL: {"n": 100, "items": [{"id": item_id} for item_id in ids]}},
    }))
    return paths[0], paths[1], lock, ids


def _digests(*paths: Path) -> tuple[str, ...]:
    return tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)


def test_materializes_deterministic_exact_hybrid_with_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm_a, arm_b, lock, ids = _sources(tmp_path, monkeypatch)
    before = _digests(arm_a, arm_b, lock)

    manifests = [tool.materialize(arm_a, arm_b, tmp_path / name, lock) for name in ("out-a", "out-b")]

    assert manifests[0] == manifests[1]
    assert manifests[0]["count"] == 100
    assert manifests[0]["routed_to_b"] == [ids[7]]
    assert _digests(arm_a, arm_b, lock) == before
    for name in ("out-a", "out-b"):
        base = tmp_path / name / manifests[0]["result"]["path"]
        header, rows = read_rowlog(base)
        assert header["result_key"] == base.stem
        assert header["arm_label"] == "hybrid:bcb_ast_validity_a_then_b"
        assert len(read_rowlog(arm_a)[1]) == 101
        assert tuple(row["id"] for row in rows.values()) == ids
        assert len(rows) == 100
        assert {frozenset(row) for row in rows.values()} == {frozenset(read_rowlog(arm_a)[1][f"{ids[0]}|first"])}
        assert rows[f"{ids[7]}|first"]["text"] == read_rowlog(arm_b)[1][f"{ids[7]}|first"]["text"]
        assert rows[f"{ids[8]}|first"]["text"] == read_rowlog(arm_a)[1][f"{ids[8]}|first"]["text"]


@pytest.mark.parametrize("mutation,match", [
    ("checksum", "checksum changed"),
    ("lock", "exactly 100 unique IDs"),
    ("schema", "source row schemas differ"),
])
def test_fails_closed_on_source_lock_or_schema_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str, match: str,
) -> None:
    arm_a, arm_b, lock, _ids = _sources(tmp_path, monkeypatch)
    if mutation == "checksum":
        with arm_a.open("ab") as stream:
            stream.write(b"\n")
    elif mutation == "lock":
        doc = json.loads(lock.read_text())
        doc["evals"][tool.EXPECTED_EVAL]["items"][-1]["id"] = doc["evals"][tool.EXPECTED_EVAL]["items"][0]["id"]
        lock.write_text(json.dumps(doc))
    else:
        lines = arm_b.read_text().splitlines()
        row = json.loads(lines[1])
        row["unexpected"] = True
        arm_b.write_bytes(lines[0].encode() + b"\n" + _line(row) + b"\n".join(line.encode() for line in lines[2:]) + b"\n")
        monkeypatch.setitem(tool.EXPECTED_SOURCES, "b", (arm_b.stem, hashlib.sha256(arm_b.read_bytes()).hexdigest()))

    with pytest.raises(tool.HybridError, match=match):
        tool.materialize(arm_a, arm_b, tmp_path / "out", lock)


def test_refuses_existing_destination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arm_a, arm_b, lock, _ids = _sources(tmp_path, monkeypatch)
    destination = tmp_path / "out"
    destination.mkdir()
    with pytest.raises(tool.HybridError, match="destination already exists"):
        tool.materialize(arm_a, arm_b, destination, lock)
