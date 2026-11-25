from __future__ import annotations

import hashlib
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


def _fixture(tmp_path: Path) -> tuple[Path, Path, dict[Path, bytes]]:
    plan = json.loads(PLAN.read_text())
    mapped_root = tmp_path / "lambda-mapped-preserved"
    native_root = tmp_path / "h200-native-preserved"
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
        root = native_root if materializer._source_kind(relative) == "native" else mapped_root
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
    return mapped_root, native_root, expected_bases


def _files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def test_materializes_exact_six_base_and_shard_roots(tmp_path: Path) -> None:
    mapped, native, expected_bases = _fixture(tmp_path)
    source_before = {
        path: path.read_bytes()
        for root in (mapped, native) for path in root.rglob("*") if path.is_file()
    }
    bases = tmp_path / "bases"
    shards = tmp_path / "shards"

    report = materializer.materialize(
        mapped_root=mapped, native_root=native, plan_path=PLAN,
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
            (native if materializer._source_kind(relative) == "native" else mapped)
            / materializer._shard_relative(relative)
        ).read_bytes()
    synthesized = (bases / builder.DEV_LB2_RELATIVE).read_bytes()
    assert synthesized == (mapped / materializer._shard_relative(builder.DEV_LB2_RELATIVE)).read_bytes().splitlines(keepends=True)[0]
    assert len(synthesized.splitlines()) == 1
    assert report["format"] == "qwen38-tp2-preserved-roots-v2"
    assert len(report["sources"]) == 6
    assert {item["provider_kind"] for item in report["sources"]} == {"mapped", "native"}
    for label in ("bases", "shards"):
        for artifact in report["artifacts"][label]:
            data = ((bases if label == "bases" else shards) / artifact["path"]).read_bytes()
            assert artifact["sha256"] == hashlib.sha256(data).hexdigest()
    assert source_before == {path: path.read_bytes() for path in source_before}


def test_synthesizes_absent_mapped_shard_only_for_base_complete_family(tmp_path: Path) -> None:
    mapped, native, _ = _fixture(tmp_path)
    relative = next(
        spec.relative for spec in builder.BASE_SPECS
        if materializer._source_kind(spec.relative) == "mapped"
    )
    base = mapped / relative
    shard = mapped / materializer._shard_relative(relative)
    shard_lines = shard.read_bytes().splitlines(keepends=True)
    base.write_bytes(base.read_bytes() + b"".join(shard_lines[1:]))
    shard.unlink()
    bases = tmp_path / "base-complete-bases"
    shards = tmp_path / "base-complete-shards"

    report = materializer.materialize(
        mapped_root=mapped, native_root=native, plan_path=PLAN,
        base_destination=bases, shard_destination=shards,
    )

    output = shards / materializer._shard_relative(relative)
    assert output.read_bytes() == base.read_bytes().splitlines(keepends=True)[0]
    assert len(output.read_bytes().splitlines()) == 1
    assert report["synthesized_header_only_shards"] == [
        materializer._shard_relative(relative).as_posix()
    ]
    source = next(item for item in report["sources"] if item["base_path"] == relative.as_posix())
    assert source["shard_present"] is False
    assert source["shard_synthesized_from_base_header"] is True
    assert source["shard_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_rejects_absent_shard_when_mapped_base_is_incomplete(tmp_path: Path) -> None:
    mapped, native, _ = _fixture(tmp_path)
    relative = next(
        spec.relative for spec in builder.BASE_SPECS
        if materializer._source_kind(spec.relative) == "mapped"
    )
    (mapped / materializer._shard_relative(relative)).unlink()
    bases = tmp_path / "incomplete-bases"
    shards = tmp_path / "incomplete-shards"

    with pytest.raises(MaterializeError, match="missing or non-regular source file"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=bases, shard_destination=shards,
        )

    assert not bases.exists()
    assert not shards.exists()


def test_rejects_existing_outputs_and_dev_base(tmp_path: Path) -> None:
    mapped, native, _ = _fixture(tmp_path)
    bases = tmp_path / "bases"
    bases.mkdir()
    with pytest.raises(MaterializeError, match="destination already exists"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=bases, shard_destination=tmp_path / "shards",
        )
    bases.rmdir()

    dev = mapped / builder.DEV_LB2_RELATIVE
    dev.parent.mkdir(parents=True, exist_ok=True)
    dev.write_bytes(_header(dev.stem) + _line({"rid": "forbidden-row"}))
    with pytest.raises(MaterializeError, match="must be absent"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=bases, shard_destination=tmp_path / "shards",
        )


def test_rejects_incomplete_duplicate_header_mismatch_and_symlink(tmp_path: Path) -> None:
    mapped, native, _ = _fixture(tmp_path / "missing")
    shard = mapped / materializer._shard_relative(builder.DEV_LB2_RELATIVE)
    lines = shard.read_bytes().splitlines(keepends=True)
    shard.write_bytes(b"".join(lines[:-1]))
    with pytest.raises(MaterializeError, match="execution is incomplete"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "missing-bases", shard_destination=tmp_path / "missing-shards",
        )

    mapped, native, _ = _fixture(tmp_path / "duplicate")
    relative = builder.BASE_SPECS[0].relative
    shard = mapped / materializer._shard_relative(relative)
    base = mapped / relative
    duplicate = json.loads(shard.read_bytes().splitlines()[1])
    base.write_bytes(base.read_bytes() + _line(duplicate))
    with pytest.raises(MaterializeError, match="ambiguous duplicate"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "duplicate-bases", shard_destination=tmp_path / "duplicate-shards",
        )

    mapped, native, _ = _fixture(tmp_path / "header")
    relative = builder.BASE_SPECS[0].relative
    base = mapped / relative
    rows = base.read_bytes().splitlines(keepends=True)[1:]
    base.write_bytes(_header(relative.stem, marker="different") + b"".join(rows))
    with pytest.raises(MaterializeError, match="headers disagree"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "header-bases", shard_destination=tmp_path / "header-shards",
        )

    mapped, native, _ = _fixture(tmp_path / "extra-shard")
    relative = builder.BASE_SPECS[0].relative
    extra = mapped / relative.with_name(f"{relative.stem}.shard1.jsonl")
    extra.write_bytes(_header(relative.stem))
    with pytest.raises(MaterializeError, match="unexpected non-canonical shards"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "extra-shard-bases", shard_destination=tmp_path / "extra-shard-shards",
        )

    mapped, native, _ = _fixture(tmp_path / "link")
    relative = builder.BASE_SPECS[0].relative
    shard = mapped / materializer._shard_relative(relative)
    real = shard.with_suffix(".real")
    shard.rename(real)
    shard.symlink_to(real)
    with pytest.raises(MaterializeError, match="symlink"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "link-bases", shard_destination=tmp_path / "link-shards",
        )


def test_requires_distinct_roots_and_never_falls_back_across_providers(tmp_path: Path) -> None:
    mapped, native, _ = _fixture(tmp_path)
    with pytest.raises(MaterializeError, match="must be distinct"):
        materializer.materialize(
            mapped_root=mapped, native_root=mapped, plan_path=PLAN,
            base_destination=tmp_path / "same-bases", shard_destination=tmp_path / "same-shards",
        )

    native_relative = next(spec.relative for spec in builder.BASE_SPECS if "native" in spec.relative.parts)
    native_base = native / native_relative
    native_shard = native / materializer._shard_relative(native_relative)
    wrong_base = mapped / native_relative
    wrong_shard = mapped / materializer._shard_relative(native_relative)
    wrong_base.parent.mkdir(parents=True, exist_ok=True)
    wrong_base.write_bytes(native_base.read_bytes())
    wrong_shard.write_bytes(native_shard.read_bytes())
    native_base.unlink()
    with pytest.raises(MaterializeError, match="missing or non-regular source file"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=tmp_path / "fallback-bases", shard_destination=tmp_path / "fallback-shards",
        )
    assert not (tmp_path / "fallback-bases").exists()
    assert not (tmp_path / "fallback-shards").exists()


def test_source_change_during_staging_fails_before_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mapped, native, _ = _fixture(tmp_path)
    watched = mapped / builder.BASE_SPECS[0].relative
    original_write_bytes = Path.write_bytes
    staged_writes = 0

    def mutating_write_bytes(path: Path, data: bytes) -> int:
        nonlocal staged_writes
        result = original_write_bytes(path, data)
        if ".materializing-" in path.as_posix():
            staged_writes += 1
            if staged_writes == 12:
                original_write_bytes(watched, watched.read_bytes() + b"\n")
        return result

    monkeypatch.setattr(Path, "write_bytes", mutating_write_bytes)
    bases = tmp_path / "changed-bases"
    shards = tmp_path / "changed-shards"
    with pytest.raises(MaterializeError, match="source changed during materialization"):
        materializer.materialize(
            mapped_root=mapped, native_root=native, plan_path=PLAN,
            base_destination=bases, shard_destination=shards,
        )
    assert not bases.exists()
    assert not shards.exists()
