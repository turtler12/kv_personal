from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import build_tp2_execution_root as builder
from campaigns.qwen38_flagship_hillclimb_20261122.build_tp2_execution_root import BuildError
from campaigns.qwen38_flagship_hillclimb_20261122.execute_tp2_blocked_plan import (
    _physical_rows,
    canonical_retry_state,
    completed_units,
    validate_plan,
)

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"


def _rowlog(result_key: str, retry_ids: tuple[str, ...]) -> bytes:
    values = [{"header": {"format": "kvt-results-v1", "result_key": result_key}}]
    values.extend(
        {
            "rid": f"{item_id}|first",
            "id": item_id,
            "pass": "first",
            "finish": "length",
            "looped": False,
            "text": f"frozen-{item_id}",
        }
        for item_id in retry_ids
    )
    return b"".join(
        (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for value in values
    )


def _fixture_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source = tmp_path / "partials"
    specs = []
    for spec in builder.BASE_SPECS:
        data = _rowlog(spec.relative.stem, spec.retry_ids)
        path = source / spec.source_relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        for relative in spec.agreement_sources:
            peer = source / relative
            peer.parent.mkdir(parents=True, exist_ok=True)
            peer.write_bytes(data)
        specs.append(replace(spec, sha256=hashlib.sha256(data).hexdigest()))
    monkeypatch.setattr(builder, "BASE_SPECS", tuple(specs))
    return source


def _validated(destination: Path):
    plan = json.loads(PLAN.read_text())
    item_lock = destination.parent / "item-lock.json"
    item_lock.write_text('{}\n')
    blocked = destination.parent / "blocked.json"
    blocked.write_text('{}\n')
    plan["item_lock_sha256"] = builder._sha256_bytes(item_lock.read_bytes())
    canonical = json.dumps({}, sort_keys=True, separators=(",", ":")).encode()
    plan["blocked_manifest_sha256"] = builder._sha256_bytes(canonical)
    plan_path = destination.parent / "validated-plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True) + "\n")
    units, results = validate_plan(
        plan,
        plan_path=plan_path,
        expected_plan_sha256=builder._sha256_bytes(plan_path.read_bytes()),
        expected_source_commit=plan["source_commit"],
        item_lock=item_lock,
        blocked_manifest=blocked,
        kvt_root=destination,
    )
    return plan, units, results


def _inventory(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def test_builds_exact_deterministic_root_and_all_391_units_dry_select(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fixture_sources(tmp_path, monkeypatch)
    first = tmp_path / "root-a"
    second = tmp_path / "root-b"
    summary = builder.build(source_root=source, plan_path=PLAN, destination=first)
    builder.build(source_root=source, plan_path=PLAN, destination=second)

    assert summary["base_count"] == 5
    assert summary["retry_first_rows"] == 16
    assert _inventory(first) == _inventory(second)
    assert len(_inventory(first)) == 5
    assert not (first / builder.DEV_LB2_RELATIVE).exists()

    plan, units, results = _validated(first)
    assert len(units) == 391
    assert completed_units(units, results) == set()
    retries = [unit for unit in units if plan["cells"][unit.cell_index]["source_kind"] == "retry"]
    missing = [unit for unit in units if plan["cells"][unit.cell_index]["source_kind"] == "missing"]
    assert len(retries) == 16
    assert len(missing) == 375
    assert all(canonical_retry_state(unit, results[unit.cell_index]) is None for unit in retries)
    assert all(canonical_retry_state(unit, results[unit.cell_index]) is None for unit in missing)

    expected_retry_ids = {item_id for spec in builder.BASE_SPECS for item_id in spec.retry_ids}
    selected_retry_ids = set()
    for cell in plan["cells"]:
        if cell["source_kind"] != "retry" or not cell["units"]:
            continue
        item_ids = tuple(unit["id"] for unit in cell["units"])
        rows = {row["rid"]: row for row in _physical_rows(results[cell["index"]])}
        for item_id in item_ids:
            first_row = rows.get(f"{item_id}|first")
            assert first_row is not None
            assert first_row["finish"] == "length"
            assert not first_row["looped"]
            assert f"{item_id}|retry" not in rows
            assert cell["plan_argv"].count("--retry-id") == len(item_ids)
            assert item_id in cell["plan_argv"]
        assert cell["retry_max_new"] == 8192
        selected_retry_ids.update(item_ids)
    assert selected_retry_ids == expected_retry_ids
    assert not list(first.rglob("*.shard*.jsonl"))
    for spec in builder.BASE_SPECS:
        assert (first / spec.relative).read_bytes() == (source / spec.source_relative).read_bytes()


def test_rejects_conflict_hash_disagreement_torn_extra_and_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _fixture_sources(tmp_path, monkeypatch)
    destination = tmp_path / "output"
    destination.mkdir()
    with pytest.raises(BuildError, match="destination already exists"):
        builder.build(source_root=source, plan_path=PLAN, destination=destination)
    destination.rmdir()

    first = builder.BASE_SPECS[0]
    path = source / first.source_relative
    path.write_bytes(path.read_bytes() + b"{}\n")
    with pytest.raises(BuildError, match="SHA256 mismatch"):
        builder.build(source_root=source, plan_path=PLAN, destination=destination)

    source = _fixture_sources(tmp_path / "again", monkeypatch)
    bcb = next(spec for spec in builder.BASE_SPECS if spec.agreement_sources)
    (source / bcb.agreement_sources[0]).write_bytes(b"different\n")
    with pytest.raises(BuildError, match="copies disagree"):
        builder.build(source_root=source, plan_path=PLAN, destination=destination)

    source = _fixture_sources(tmp_path / "torn", monkeypatch)
    first = builder.BASE_SPECS[0]
    torn = (source / first.source_relative).read_bytes().rstrip(b"\n")
    (source / first.source_relative).write_bytes(torn)
    patched = tuple(replace(spec, sha256=hashlib.sha256(torn).hexdigest()) if spec == first else spec for spec in builder.BASE_SPECS)
    monkeypatch.setattr(builder, "BASE_SPECS", patched)
    with pytest.raises(BuildError, match="torn"):
        builder.build(source_root=source, plan_path=PLAN, destination=destination)

    source = _fixture_sources(tmp_path / "link", monkeypatch)
    first = builder.BASE_SPECS[0]
    target = source / first.source_relative
    real = target.with_suffix(".real")
    target.rename(real)
    target.symlink_to(real)
    with pytest.raises(BuildError, match="symlink"):
        builder.build(source_root=source, plan_path=PLAN, destination=destination)


def test_rejects_plan_retry_or_result_inventory_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _fixture_sources(tmp_path, monkeypatch)
    plan = json.loads(PLAN.read_text())
    plan["cells"][4]["units"][0]["id"] = "changed"
    changed = tmp_path / "changed-plan.json"
    changed.write_text(json.dumps(plan) + "\n")
    with pytest.raises(BuildError, match="retry ID inventory changed"):
        builder.build(source_root=source, plan_path=changed, destination=tmp_path / "out")

    plan = json.loads(PLAN.read_text())
    plan["cells"][0]["canonical_result_relative"] = "results/other.jsonl"
    changed.write_text(json.dumps(plan) + "\n")
    with pytest.raises(BuildError, match="result inventory changed"):
        builder.build(source_root=source, plan_path=changed, destination=tmp_path / "out")
