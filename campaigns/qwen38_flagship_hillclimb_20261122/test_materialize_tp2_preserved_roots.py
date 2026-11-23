from __future__ import annotations

import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122 import build_tp2_execution_root as builder
from campaigns.qwen38_flagship_hillclimb_20261122 import materialize_tp2_preserved_roots as materializer
from campaigns.qwen38_flagship_hillclimb_20261122.materialize_tp2_preserved_roots import MaterializeError

ROOT = Path(__file__).parent
PLAN = ROOT / "tp2-blocked-plan-20261123.json"


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(result_key: str, marker: str = "exact") -> bytes:
    return _line({"header": {"format": "kvt-results-v1", "marker": marker, "result_key": result_key}})


def _fixture(tmp_path: Path) -> tuple[Path, dict[Path, bytes]]:
    plan = json.loads(PLAN.read_text())
    root = tmp_path / "execution"
    expected_bases: dict[Path, bytes] = {}
    by_base: dict[Path, list[dict[str, object]]] = {}
    for cell in plan["cells"]:
        relative = Path(cell["canonical_result_relative"])
        pass_name = "retry" if cell["source_kind"] == "retry" else "first"
        by_base.setdefault(relative, []).extend(
            {"rid": f"{unit['id']}|{pass_name}", "id": unit["id"], "pass": pass_name, "text": "done"}
            for unit in cell["units"]
        )
    for relative, rows in by_base.items():
        header = _header(relative.stem)
        shard = root / materializer._shard_relative(relative)
        shard.parent.mkdir(parents=True, exist_ok=True)
        shard.write_bytes(header + b"".join(_line(row) for row in rows))
        if relative != builder.DEV_LB2_RELATIVE:
            base = root / relative
            base.parent.mkdir(parents=True, exist_ok=True)
            base_data = header + _line({"rid": f"historical-{relative.stem}", "id": "historical", "pass": "first"})
            base.write_bytes(base_data)
            expected_bases[relative] = base_data
        else:
            expected_bases[relative] = header
    return root, expected_bases


def _files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_materializes_exact_six_base_and_shard_roots(tmp_path: Path) -> None:
    source, expected_bases = _fixture(tmp_path)
    bases = tmp_path / "bases"
    shards = tmp_path / "shards"

    report = materializer.materialize(
        execution_root=source, plan_path=PLAN,
        base_destination=bases, shard_destination=shards,
    )

    assert report["completed_logical"] == 391
    assert report["synthesized_header_only_base"] == builder.DEV_LB2_RELATIVE.as_posix()
    assert len(_files(bases)) == len(_files(shards)) == 6
    assert _files(bases) == sorted(path.as_posix() for path in expected_bases)
    assert _files(shards) == sorted(materializer._shard_relative(path).as_posix() for path in expected_bases)
    for relative, data in expected_bases.items():
        assert (bases / relative).read_bytes() == data
        assert (shards / materializer._shard_relative(relative)).read_bytes() == (
            source / materializer._shard_relative(relative)
        ).read_bytes()
    synthesized = (bases / builder.DEV_LB2_RELATIVE).read_bytes()
    assert synthesized == (source / materializer._shard_relative(builder.DEV_LB2_RELATIVE)).read_bytes().splitlines(keepends=True)[0]
    assert len(synthesized.splitlines()) == 1


def test_rejects_existing_outputs_and_dev_base(tmp_path: Path) -> None:
    source, _ = _fixture(tmp_path)
    bases = tmp_path / "bases"
    bases.mkdir()
    with pytest.raises(MaterializeError, match="destination already exists"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=bases, shard_destination=tmp_path / "shards",
        )
    bases.rmdir()

    dev = source / builder.DEV_LB2_RELATIVE
    dev.parent.mkdir(parents=True, exist_ok=True)
    dev.write_bytes(_header(dev.stem) + _line({"rid": "forbidden-row"}))
    with pytest.raises(MaterializeError, match="must be absent"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=bases, shard_destination=tmp_path / "shards",
        )


def test_rejects_incomplete_duplicate_header_mismatch_and_symlink(tmp_path: Path) -> None:
    source, _ = _fixture(tmp_path / "missing")
    shard = source / materializer._shard_relative(builder.DEV_LB2_RELATIVE)
    lines = shard.read_bytes().splitlines(keepends=True)
    shard.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(MaterializeError, match="execution is incomplete"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=tmp_path / "missing-bases", shard_destination=tmp_path / "missing-shards",
        )

    source, _ = _fixture(tmp_path / "duplicate")
    relative = builder.BASE_SPECS[0].relative
    shard = source / materializer._shard_relative(relative)
    base = source / relative
    duplicate = json.loads(shard.read_bytes().splitlines()[1])
    base.write_bytes(base.read_bytes() + _line(duplicate))
    with pytest.raises(MaterializeError, match="ambiguous duplicate"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=tmp_path / "duplicate-bases", shard_destination=tmp_path / "duplicate-shards",
        )

    source, _ = _fixture(tmp_path / "header")
    relative = builder.BASE_SPECS[0].relative
    base = source / relative
    rows = base.read_bytes().splitlines(keepends=True)[1:]
    base.write_bytes(_header(relative.stem, marker="different") + b"".join(rows))
    with pytest.raises(MaterializeError, match="headers disagree"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=tmp_path / "header-bases", shard_destination=tmp_path / "header-shards",
        )

    source, _ = _fixture(tmp_path / "extra-shard")
    relative = builder.BASE_SPECS[0].relative
    extra = source / relative.with_name(f"{relative.stem}.shard1.jsonl")
    extra.write_bytes(_header(relative.stem))
    with pytest.raises(MaterializeError, match="unexpected non-canonical shards"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=tmp_path / "extra-shard-bases", shard_destination=tmp_path / "extra-shard-shards",
        )

    source, _ = _fixture(tmp_path / "link")
    relative = builder.BASE_SPECS[0].relative
    shard = source / materializer._shard_relative(relative)
    real = shard.with_suffix(".real")
    shard.rename(real)
    shard.symlink_to(real)
    with pytest.raises(MaterializeError, match="symlink"):
        materializer.materialize(
            execution_root=source, plan_path=PLAN,
            base_destination=tmp_path / "link-bases", shard_destination=tmp_path / "link-shards",
        )
