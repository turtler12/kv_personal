from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import (
    requested_cells,
)
from campaigns.qwen38_flagship_hillclimb_20261122.overlay_provider_results import (
    SPEC_FORMAT,
    OverlayError,
    materialize,
)


def _line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _header(eval_id: str, arm: str, result_key: str) -> dict[str, object]:
    header: dict[str, object] = {
        "format": "kvt-result-v1", "eval_id": eval_id, "result_key": result_key,
        "arm_label": arm if arm != "native:receiver" else "native:qwen3.8-27b",
    }
    if arm == "native:receiver":
        header["arm"] = {"kind": "native", "model": {"hf_id": "Qwen/Qwen3.8-27B"}}
    return header


def _base_path(root: Path, eval_id: str, arm: str) -> Path:
    key = hashlib.sha256(f"{eval_id}|{arm}".encode()).hexdigest()[:16]
    return root / "results" / eval_id / "cell" / f"{key}.jsonl"


def _write_cell(root: Path, eval_id: str, arm: str, *, marker: str = "base") -> Path:
    base = _base_path(root, eval_id, arm)
    base.parent.mkdir(parents=True, exist_ok=True)
    result_key = base.stem
    base.write_bytes(
        _line({"header": _header(eval_id, arm, result_key)})
        + _line({"rid": "item|first", "id": "item", "pass": "first", "marker": marker})
    )
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    score.parent.mkdir()
    score.write_bytes(
        _line({"header": {"format": "kvt-scores-v1", "result_key": result_key, "scorer": "exact@v1"}})
        + _line({"rid": "item|first|sha", "score": 1.0})
    )
    return base


def _provider_root(tmp_path: Path, provider: str = "runpod") -> Path:
    root = tmp_path / "preserved"
    for cell in requested_cells():
        if cell.provider == provider:
            _write_cell(root, cell.eval_id, cell.arm)
    return root


def _copy_cell(source_root: Path, target_root: Path, eval_id: str, arm: str) -> Path:
    source = _base_path(source_root, eval_id, arm)
    relative = source.relative_to(source_root)
    target = target_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    source_score = source.parent / f"{source.stem}.scores" / "exact@v1.jsonl"
    target_score = target.parent / f"{target.stem}.scores" / "exact@v1.jsonl"
    target_score.parent.mkdir()
    target_score.write_bytes(source_score.read_bytes())
    return target


def _spec(path: Path, cells: list[dict[str, object]]) -> Path:
    path.write_text(json.dumps({"format": SPEC_FORMAT, "cells": cells}))
    return path


def _digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_materializes_exact_and_shard_overlays_deterministically(tmp_path: Path) -> None:
    base_root = _provider_root(tmp_path)
    cells = [cell for cell in requested_cells() if cell.provider == "runpod"]
    exact_cell, shard_cell = cells[0], cells[-1]

    exact_root = tmp_path / "exact"
    exact_base = _copy_cell(base_root, exact_root, exact_cell.eval_id, exact_cell.arm)
    exact_lines = exact_base.read_text().splitlines()
    exact_row = json.loads(exact_lines[1])
    exact_row["marker"] = "completed-exact-bcb"
    exact_base.write_bytes(exact_lines[0].encode() + b"\n" + _line(exact_row))

    shard_root = tmp_path / "retry"
    shard_base = _copy_cell(base_root, shard_root, shard_cell.eval_id, shard_cell.arm)
    retry_shard = shard_base.with_name(f"{shard_base.stem}.shard7.jsonl")
    retry_shard.write_bytes(
        _line({"header": {**_header(shard_cell.eval_id, shard_cell.arm, shard_base.stem), "shard": 7}})
        + _line({"rid": "item|retry", "id": "item", "pass": "retry", "marker": "high-context"})
    )
    retry_score = shard_base.parent / f"{shard_base.stem}.scores" / "exact@v1.jsonl"
    with retry_score.open("ab") as stream:
        stream.write(_line({"rid": "item|retry|sha2", "score": 1.0}))
    (retry_score.parent / "._exact@v1.jsonl").write_bytes(b"")

    spec = _spec(tmp_path / "spec.json", [
        {"provider": "runpod", "mode": "exact", "eval_id": exact_cell.eval_id,
         "arm": exact_cell.arm, "root": str(exact_root), "result_key": exact_base.stem},
        {"provider": "runpod", "mode": "shard", "eval_id": shard_cell.eval_id,
         "arm": shard_cell.arm, "root": str(shard_root), "result_key": shard_base.stem},
    ])
    before = _digests(base_root)

    manifests = []
    for name in ("out-a", "out-b"):
        destination = tmp_path / name
        manifests.append(materialize(
            provider="runpod", base_root=base_root, overlay_spec=spec, destination=destination,
        ))
        modes = {(cell["eval_id"], cell["arm"]): cell["mode"] for cell in manifests[-1]["cells"]}
        assert modes[(exact_cell.eval_id, exact_cell.arm)] == "exact"
        assert modes[(shard_cell.eval_id, shard_cell.arm)] == "shard"
        assert json.loads(_base_path(destination, exact_cell.eval_id, exact_cell.arm).read_text().splitlines()[1])["marker"] == "completed-exact-bcb"
        assert (destination / retry_shard.relative_to(shard_root)).is_file()
        output_score = destination / retry_score.relative_to(shard_root)
        assert len(output_score.read_text().splitlines()) == 3

    assert manifests[0] == manifests[1]
    assert _digests(base_root) == before


@pytest.mark.parametrize("mutation,match", [
    ("result_key", "canonical result key changed"),
    ("base", "changed preserved base RowLog"),
    ("shard", "conflicts with preserved artifact"),
    ("score", "conflicts with preserved artifact"),
])
def test_shard_overlay_rejects_identity_and_append_conflicts(
    tmp_path: Path, mutation: str, match: str
) -> None:
    base_root = _provider_root(tmp_path)
    cell = next(cell for cell in requested_cells() if cell.provider == "runpod")
    overlay_root = tmp_path / "overlay"
    overlay_base = _copy_cell(base_root, overlay_root, cell.eval_id, cell.arm)
    preserved_base = _base_path(base_root, cell.eval_id, cell.arm)

    if mutation == "result_key":
        lines = overlay_base.read_text().splitlines()
        header = json.loads(lines[0])
        header["header"]["result_key"] = "different"
        overlay_base.write_bytes(_line(header) + lines[1].encode() + b"\n")
    elif mutation == "base":
        with overlay_base.open("ab") as stream:
            stream.write(_line({"rid": "changed|first", "id": "changed", "pass": "first"}))
    elif mutation == "shard":
        for root, marker in ((base_root, "old"), (overlay_root, "new")):
            base = _base_path(root, cell.eval_id, cell.arm)
            shard = base.with_name(f"{base.stem}.shard1.jsonl")
            shard.write_bytes(
                _line({"header": {**_header(cell.eval_id, cell.arm, preserved_base.stem), "shard": 1}})
                + _line({"rid": "retry", "marker": marker})
            )
    else:
        score = overlay_base.parent / f"{overlay_base.stem}.scores" / "exact@v1.jsonl"
        lines = score.read_text().splitlines()
        score.write_bytes(lines[0].encode() + b"\n" + _line({"rid": "replacement", "score": 0.0}))

    spec = _spec(tmp_path / "spec.json", [{
        "provider": "runpod", "mode": "shard", "eval_id": cell.eval_id,
        "arm": cell.arm, "root": str(overlay_root),
    }])
    destination = tmp_path / "output"
    with pytest.raises(OverlayError, match=match):
        materialize(provider="runpod", base_root=base_root, overlay_spec=spec, destination=destination)
    assert not destination.exists()


def test_rejects_wrong_provider_duplicate_and_changed_path(tmp_path: Path) -> None:
    base_root = _provider_root(tmp_path)
    cell = next(cell for cell in requested_cells() if cell.provider == "runpod")
    overlay_root = tmp_path / "overlay"
    overlay_base = _copy_cell(base_root, overlay_root, cell.eval_id, cell.arm)

    wrong = _spec(tmp_path / "wrong.json", [{
        "provider": "lambda", "mode": "exact", "eval_id": cell.eval_id,
        "arm": cell.arm, "root": str(overlay_root),
    }])
    with pytest.raises(OverlayError, match="mixes providers"):
        materialize(provider="runpod", base_root=base_root, overlay_spec=wrong, destination=tmp_path / "wrong-out")

    duplicate = _spec(tmp_path / "duplicate.json", [
        {"provider": "runpod", "mode": "exact", "eval_id": cell.eval_id,
         "arm": cell.arm, "root": str(overlay_root)},
        {"provider": "runpod", "mode": "shard", "eval_id": cell.eval_id,
         "arm": cell.arm, "root": str(overlay_root)},
    ])
    with pytest.raises(OverlayError, match="duplicate overlay entry"):
        materialize(provider="runpod", base_root=base_root, overlay_spec=duplicate, destination=tmp_path / "dup-out")

    moved = overlay_root / "results" / "moved" / overlay_base.name
    moved.parent.mkdir(parents=True)
    overlay_base.rename(moved)
    overlay_base.parent.joinpath(f"{overlay_base.stem}.scores").rename(moved.parent / f"{moved.stem}.scores")
    changed = _spec(tmp_path / "changed.json", [{
        "provider": "runpod", "mode": "exact", "eval_id": cell.eval_id,
        "arm": cell.arm, "root": str(overlay_root),
    }])
    with pytest.raises(OverlayError, match="canonical result path changed"):
        materialize(provider="runpod", base_root=base_root, overlay_spec=changed, destination=tmp_path / "changed-out")
