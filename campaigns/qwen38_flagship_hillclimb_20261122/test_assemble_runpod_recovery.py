from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.assemble_runpod_recovery import (
    ROOT_OWNERSHIP,
    RecoveryAssemblyError,
    assemble,
    owned_cells,
)


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(eval_id: str, arm: str, result_key: str) -> dict[str, object]:
    header: dict[str, object] = {
        "format": "kvt-result-v1",
        "eval_id": eval_id,
        "arm_label": arm if arm != "native:receiver" else "native:qwen3.8-27b",
        "result_key": result_key,
    }
    if arm == "native:receiver":
        header["arm"] = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3.8-27B"}}
    return header


def _write_cell(root: Path, eval_id: str, arm: str, *, name: str | None = None) -> Path:
    result_key = f"{eval_id}|{arm}"
    filename = name or f"{eval_id.replace('@', '-')}-{arm.replace(':', '-')}.jsonl"
    base = root / "results" / "recovered" / filename
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_bytes(
        _line({"header": _header(eval_id, arm, result_key)})
        + _line({"rid": "base|first", "id": "base", "pass": "first"})
    )
    shard = base.with_name(f"{base.stem}.shard2.jsonl")
    shard.write_bytes(
        _line({"header": {**_header(eval_id, arm, result_key), "shard": 2}})
        + _line({"rid": "shard|first", "id": "shard", "pass": "first"})
    )
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    score.parent.mkdir()
    score.write_bytes(
        _line({"header": {"format": "kvt-scores-v1", "result_key": result_key, "scorer": "exact@v1"}})
        + _line({"rid": "base|first|sha", "score": 1.0})
    )
    return base


def _roots(tmp_path: Path) -> dict[str, Path]:
    roots = {name: tmp_path / name for name in ROOT_OWNERSHIP}
    for root_name, eval_id, arm in owned_cells():
        _write_cell(roots[root_name], eval_id, arm)
    return roots


def _digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def _assemble(roots: dict[str, Path], destination: Path) -> dict[str, object]:
    return assemble(root_a=roots["A"], root_b=roots["B"], root_c=roots["C"], destination=destination)


def test_ownership_is_exactly_the_assigned_19_cells() -> None:
    cells = owned_cells()
    assert len(cells) == len(set(cells)) == 19
    assert {name: sum(root_name == name for root_name, _, _ in cells) for name in ROOT_OWNERSHIP} == {
        "A": 6,
        "B": 7,
        "C": 6,
    }


def test_assembles_deterministically_preserving_companions_and_ignoring_stale(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    stale = _write_cell(roots["A"], "parity_mbpp257@off", "map:sup1k_s2_tok")
    before = {name: _digests(root) for name, root in roots.items()}
    manifests = []

    for name in ("first", "second"):
        destination = tmp_path / name
        manifest = _assemble(roots, destination)
        manifests.append(manifest)
        assert len(manifest["cells"]) == 19
        assert not (destination / stale.relative_to(roots["A"])).exists()
        artifacts = [artifact for cell in manifest["cells"] for artifact in cell["artifacts"]]
        assert len(artifacts) == 57
        assert all((destination / artifact["path"]).is_file() for artifact in artifacts)
        assert all(path.parts[0] == "results" for path in map(Path, (a["path"] for a in artifacts)))

    assert manifests[0] == manifests[1]
    assert before == {name: _digests(root) for name, root in roots.items()}


def test_rejects_missing_and_duplicate_owned_cells_without_publishing(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    eval_id, arm = ROOT_OWNERSHIP["A"][0]
    base = next(
        path
        for path in (roots["A"] / "results").rglob("*.jsonl")
        if ".shard" not in path.name
        and _header(eval_id, arm, f"{eval_id}|{arm}") == json.loads(path.read_text().splitlines()[0])["header"]
    )
    base.unlink()
    with pytest.raises(RecoveryAssemblyError, match="missing owned cells in root A"):
        _assemble(roots, tmp_path / "missing")
    assert not (tmp_path / "missing").exists()

    roots = _roots(tmp_path / "duplicate-case")
    _write_cell(roots["A"], eval_id, arm, name="duplicate.jsonl")
    with pytest.raises(RecoveryAssemblyError, match="duplicate owned cell"):
        _assemble(roots, tmp_path / "duplicate")
    assert not (tmp_path / "duplicate").exists()


def test_rejects_torn_shard_and_conflicting_score_without_publishing(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    shard = next((roots["B"] / "results").rglob("*.shard2.jsonl"))
    shard.write_bytes(shard.read_bytes().rstrip(b"\n"))
    with pytest.raises(RecoveryAssemblyError, match="torn or empty RowLog"):
        _assemble(roots, tmp_path / "torn")
    assert not (tmp_path / "torn").exists()

    roots = _roots(tmp_path / "score-case")
    score = next((roots["C"] / "results").rglob("*.scores/*.jsonl"))
    score.write_bytes(_line({"header": {"format": "kvt-scores-v1", "result_key": "wrong"}}))
    with pytest.raises(RecoveryAssemblyError, match="conflicting score/result key"):
        _assemble(roots, tmp_path / "score-conflict")
    assert not (tmp_path / "score-conflict").exists()


def test_rejects_conflicting_selected_relative_paths(tmp_path: Path) -> None:
    roots = _roots(tmp_path)
    b_eval, b_arm = ROOT_OWNERSHIP["B"][0]
    b_base = next(
        path
        for path in (roots["B"] / "results").rglob("*.jsonl")
        if ".shard" not in path.name
        and json.loads(path.read_text().splitlines()[0])["header"].get("eval_id") == b_eval
        and json.loads(path.read_text().splitlines()[0])["header"].get("arm_label") == b_arm
    )
    relative = b_base.relative_to(roots["B"])
    a_eval, a_arm = ROOT_OWNERSHIP["A"][0]
    a_base = next(
        path
        for path in (roots["A"] / "results").rglob("*.jsonl")
        if ".shard" not in path.name
        and json.loads(path.read_text().splitlines()[0])["header"].get("eval_id") == a_eval
        and json.loads(path.read_text().splitlines()[0])["header"].get("arm_label") == a_arm
    )
    target = roots["A"] / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    a_base.rename(target)
    a_base.with_name(f"{a_base.stem}.shard2.jsonl").rename(target.with_name(f"{target.stem}.shard2.jsonl"))
    a_base.with_name(f"{a_base.stem}.scores").rename(target.with_name(f"{target.stem}.scores"))

    with pytest.raises(RecoveryAssemblyError, match="conflicting selected artifact path"):
        _assemble(roots, tmp_path / "conflict")
    assert not (tmp_path / "conflict").exists()
