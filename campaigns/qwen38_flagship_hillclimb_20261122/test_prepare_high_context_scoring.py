from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import prepare_high_context_scoring as tool


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _lock(path: Path, *, schema: int = 2) -> Path:
    path.write_text(json.dumps({
        "schema_version": schema,
        "evals": {
            "parity_mrcr200@off": {"n": 2, "items": [{"id": "m1"}, {"id": "m2"}]},
            "parity_longbench2_200@off": {"n": 2, "items": [{"id": "l1"}, {"id": "l2"}]},
        },
    }))
    return path


def _write_cell(root: Path, eval_id: str, arm: str, result_key: str, *, shard: bool = False) -> None:
    relative = tool._result_relative(eval_id, arm, result_key)
    base = root / relative
    base.parent.mkdir(parents=True, exist_ok=True)
    item = "m1" if eval_id.startswith("parity_mrcr") else "l1"
    header = {"format": "kvt-result-v1", "eval_id": eval_id, "result_key": result_key, "arm_label": arm}
    base.write_bytes(_line({"header": header}) + _line({"rid": f"{item}|first", "id": item, "pass": "first"}))
    if shard:
        other = "m2" if item == "m1" else "l2"
        base.with_name(f"{base.stem}.shard0.jsonl").write_bytes(
            _line({"header": {**header, "shard": 0}})
            + _line({"rid": f"{other}|first", "id": other, "pass": "first"})
        )


def _roots(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    preserved = tmp_path / "preserved"
    recoveries = {lane: tmp_path / f"recovery-{lane}" for lane in "abc"}
    for eval_id, arm, key, _scorer, lane in tool.CELLS:
        _write_cell(preserved, eval_id, arm, key)
        _write_cell(recoveries[lane], eval_id, arm, key, shard=True)
    for root in (preserved, *recoveries.values()):
        (root / "results").mkdir(parents=True, exist_ok=True)
    return preserved, recoveries


def test_builds_exact_six_cell_overlay_and_scoring_plan(tmp_path: Path) -> None:
    preserved, recoveries = _roots(tmp_path)
    lock = _lock(tmp_path / "item-lock.json")
    destination = tmp_path / "scored-root"

    plan = tool.build_plan(item_lock=lock, preserved_root=preserved, recovery_roots=recoveries,
                           destination=destination)

    assert plan["format"] == tool.FORMAT
    assert plan["item_lock_sha256"] == hashlib.sha256(lock.read_bytes()).hexdigest()
    assert len(plan["cells"]) == 6
    assert [cell["arm"] for cell in plan["cells"]] == [cell[1] for cell in tool.CELLS]
    assert {cell["scorer"] for cell in plan["cells"]} == {"mrcr@v1", "letter@v1"}
    assert all(cell["score_key"].startswith(("score-mrcr/", "score-letter/")) for cell in plan["cells"])
    assert all(entry["mode"] == "shard" for entry in plan["overlay_spec"]["cells"])
    assert all(Path(entry["root"]) == recoveries[entry["arm"] == "native:receiver" and "c" or
                                                    ("b" if entry["eval_id"].startswith("parity_longbench") else "a")].resolve()
               for entry in plan["overlay_spec"]["cells"])


def test_writes_deterministic_nonexecuting_artifacts(tmp_path: Path) -> None:
    preserved, recoveries = _roots(tmp_path)
    plan = tool.build_plan(item_lock=_lock(tmp_path / "lock.json"), preserved_root=preserved,
                           recovery_roots=recoveries, destination=tmp_path / "destination")
    outputs = []
    for name in ("prepared-a", "prepared-b"):
        output = tmp_path / name
        tool.write_plan(plan, output)
        outputs.append({path.name: path.read_bytes() for path in output.iterdir()})
        script = (output / "run-after-exact-shards-complete.sh").read_text()
        assert script.count("exact_score_recovery") == 6
        assert script.count("overlay_provider_results") == 1
        assert "shasum -a 256" in script
        assert "--execute" not in script
        assert "kvt run" not in script
    # Output paths differ inside the generated script, while the plan and overlay are byte-stable.
    assert outputs[0]["plan.json"] == outputs[1]["plan.json"]
    assert outputs[0]["overlay-spec.json"] == outputs[1]["overlay-spec.json"]


@pytest.mark.parametrize("mutation,match", [
    ("schema", "schema-v2"),
    ("unknown_id", "outside schema-v2 lock"),
    ("wrong_key", "identity mismatch"),
    ("existing_destination", "must not exist"),
])
def test_fails_closed_on_contract_or_identity_drift(tmp_path: Path, mutation: str, match: str) -> None:
    preserved, recoveries = _roots(tmp_path)
    lock = _lock(tmp_path / "lock.json", schema=1 if mutation == "schema" else 2)
    destination = tmp_path / "destination"
    eval_id, arm, key, _scorer, lane = tool.CELLS[0]
    base = recoveries[lane] / tool._result_relative(eval_id, arm, key)
    if mutation in {"unknown_id", "wrong_key"}:
        header = {"format": "kvt-result-v1", "eval_id": eval_id,
                  "result_key": "wrong" if mutation == "wrong_key" else key, "arm_label": arm}
        item = "unknown" if mutation == "unknown_id" else "m1"
        base.write_bytes(_line({"header": header}) + _line({"rid": f"{item}|first", "id": item, "pass": "first"}))
        base.with_name(f"{base.stem}.shard0.jsonl").unlink()
    if mutation == "existing_destination":
        destination.mkdir()

    with pytest.raises(tool.PreparationError, match=match):
        tool.build_plan(item_lock=lock, preserved_root=preserved, recovery_roots=recoveries,
                        destination=destination)


def test_rejects_torn_or_mismatched_shard(tmp_path: Path) -> None:
    preserved, recoveries = _roots(tmp_path)
    eval_id, arm, key, _scorer, lane = tool.CELLS[-1]
    base = recoveries[lane] / tool._result_relative(eval_id, arm, key)
    shard = base.with_name(f"{base.stem}.shard0.jsonl")
    shard.write_bytes(shard.read_bytes().removesuffix(b"\n"))

    with pytest.raises(tool.PreparationError, match="torn"):
        tool.build_plan(item_lock=_lock(tmp_path / "lock.json"), preserved_root=preserved,
                        recovery_roots=recoveries, destination=tmp_path / "destination")
