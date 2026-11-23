from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import assemble_high_context_lanes as tool
from campaigns.qwen38_flagship_hillclimb_20261122 import prepare_high_context_scoring as scoring
from kvt.store.rowlog import read_with_shards


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(eval_id: str, arm: str, result_key: str, *, shard: int | None = None) -> dict[str, object]:
    value: dict[str, object] = {
        "format": "kvt-result-v1", "eval_id": eval_id,
        "arm_label": arm, "result_key": result_key,
    }
    if shard is not None:
        value["shard"] = shard
    return value


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    preserved, tp1, tp2 = tmp_path / "preserved", tmp_path / "tp1", tmp_path / "tp2"
    for root in (preserved, tp1, tp2):
        (root / "results").mkdir(parents=True)
    for index, (eval_id, arm, result_key, _scorer, _lane) in enumerate(scoring.CELLS):
        relative = scoring._result_relative(eval_id, arm, result_key)
        base = preserved / relative
        base.parent.mkdir(parents=True, exist_ok=True)
        prefix = "m" if eval_id.startswith("parity_mrcr") else "l"
        base.write_bytes(
            _line({"header": _header(eval_id, arm, result_key)})
            + _line({"rid": f"{prefix}0|first", "id": f"{prefix}0", "pass": "first"})
        )
        for source_index, root in enumerate((tp1, tp2), 1):
            source = root / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            shard = source.with_name(f"{source.stem}.shard0.jsonl")
            item = f"{prefix}{index * 2 + source_index}"
            shard.write_bytes(
                _line({"header": _header(eval_id, arm, result_key, shard=0)})
                + _line({"rid": f"{item}|first", "id": item, "pass": "first"})
            )
    return preserved, tp1, tp2


def _assemble(tmp_path: Path, inputs: tuple[Path, Path, Path], suffix: str = "") -> dict[str, object]:
    preserved, tp1, tp2 = inputs
    return tool.assemble(
        preserved_root=preserved, tp1_root=tp1, tp2_root=tp2,
        recovery_a=tmp_path / f"recovery-a{suffix}",
        recovery_b=tmp_path / f"recovery-b{suffix}",
        recovery_c=tmp_path / f"recovery-c{suffix}",
    )


def _tree_digest(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_assembles_six_canonical_cells_into_deterministic_abc_lanes(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    before = [_tree_digest(root) for root in inputs]
    first = _assemble(tmp_path, inputs, "-one")
    second = _assemble(tmp_path, inputs, "-two")

    assert first == second
    assert {lane: len(value["cells"]) for lane, value in first["lanes"].items()} == {"A": 3, "B": 2, "C": 1}
    assert before == [_tree_digest(root) for root in inputs]
    for suffix in ("-one", "-two"):
        roots = {lane: tmp_path / f"recovery-{lane.lower()}{suffix}" for lane in "ABC"}
        for eval_id, arm, result_key, _scorer, lane in scoring.CELLS:
            base = roots[lane.upper()] / scoring._result_relative(eval_id, arm, result_key)
            header, rows = read_with_shards(base)
            assert header["result_key"] == result_key
            assert len(rows) == 3
            assert base.stem == result_key
        for root in roots.values():
            inventory = (root / "high-context-lane.sha256").read_text().splitlines()
            assert inventory == sorted(inventory, key=lambda line: line.split("  ", 1)[1])
            assert any(line.endswith("high-context-lane-manifest.json") for line in inventory)


def test_outputs_feed_prepare_high_context_scoring_without_path_or_key_rewrites(tmp_path: Path) -> None:
    preserved, tp1, tp2 = _inputs(tmp_path)
    _assemble(tmp_path, (preserved, tp1, tp2))
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({
        "schema_version": 2,
        "evals": {
            "parity_mrcr200@off": {"n": 20, "items": [{"id": f"m{i}"} for i in range(20)]},
            "parity_longbench2_200@off": {"n": 20, "items": [{"id": f"l{i}"} for i in range(20)]},
        },
    }))
    plan = scoring.build_plan(
        item_lock=lock, preserved_root=preserved,
        recovery_roots={lane: tmp_path / f"recovery-{lane}" for lane in "abc"},
        destination=tmp_path / "scored",
    )
    assert len(plan["cells"]) == 6
    assert [cell["result_key"] for cell in plan["cells"]] == [cell[2] for cell in scoring.CELLS]


@pytest.mark.parametrize("mutation,match", [
    ("torn", "torn or empty"),
    ("wrong_key", "identity mismatch"),
    ("base_in_shards", "not shard-only"),
    ("preserved_shard", "undeclared shards"),
    ("symlink", "refusing symlink"),
])
def test_fails_closed_without_publishing(tmp_path: Path, mutation: str, match: str) -> None:
    preserved, tp1, tp2 = _inputs(tmp_path)
    eval_id, arm, result_key, _scorer, _lane = scoring.CELLS[0]
    relative = scoring._result_relative(eval_id, arm, result_key)
    shard = tp1 / relative.parent / f"{result_key}.shard0.jsonl"
    if mutation == "torn":
        shard.write_bytes(shard.read_bytes().rstrip(b"\n"))
    elif mutation == "wrong_key":
        shard.write_bytes(_line({"header": _header(eval_id, arm, "wrong", shard=0)}))
    elif mutation == "base_in_shards":
        (tp1 / relative).write_bytes((preserved / relative).read_bytes())
    elif mutation == "preserved_shard":
        extra = (preserved / relative).with_name(f"{result_key}.shard9.jsonl")
        extra.write_bytes(shard.read_bytes())
    elif mutation == "symlink":
        (tp1 / "results" / "unsafe").symlink_to(shard)

    with pytest.raises(tool.LaneAssemblyError, match=match):
        _assemble(tmp_path, (preserved, tp1, tp2))
    assert not any((tmp_path / f"recovery-{lane}").exists() for lane in "abc")


def test_rejects_duplicate_and_conflicting_rids(tmp_path: Path) -> None:
    for conflicting in (False, True):
        case = tmp_path / ("conflict" if conflicting else "duplicate")
        preserved, tp1, tp2 = _inputs(case)
        eval_id, arm, result_key, _scorer, _lane = scoring.CELLS[0]
        relative = scoring._result_relative(eval_id, arm, result_key)
        tp1_shard = tp1 / relative.parent / f"{result_key}.shard0.jsonl"
        row = json.loads(tp1_shard.read_text().splitlines()[1])
        if conflicting:
            row["id"] = "changed"
        tp2_shard = tp2 / relative.parent / f"{result_key}.shard0.jsonl"
        tp2_shard.write_bytes(_line({"header": _header(eval_id, arm, result_key, shard=0)}) + _line(row))
        with pytest.raises(tool.LaneAssemblyError, match="conflicting" if conflicting else "duplicate"):
            _assemble(case, (preserved, tp1, tp2))
