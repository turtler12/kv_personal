from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.curate_provider_results import (
    ALL_EVALS,
    BCB_MAPPED_ARM,
    GENERIC_TASK_MAPPED_ARMS,
    LAMBDA_MAPPED_EVALS,
    LAMBDA_NATIVE_EVALS,
    NATIVE_ARM,
    RUNPOD_AUX_MAPPED_EVALS,
    RUNPOD_NATIVE_EVALS,
    CurationError,
    curate,
    requested_cells,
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


def _write_cell(root: Path, eval_id: str, arm: str, *, suffix: str = "") -> Path:
    safe_eval = eval_id.replace("@", "-")
    safe_arm = arm.replace(":", "-")
    base = root / "results" / safe_eval / f"{safe_arm}{suffix}.jsonl"
    base.parent.mkdir(parents=True, exist_ok=True)
    result_key = f"{eval_id}|{arm}{suffix}"
    base.write_bytes(
        _line({"header": _header(eval_id, arm, result_key)})
        + _line({"rid": "item|first", "id": "item", "pass": "first"})
    )
    shard = base.with_name(f"{base.stem}.shard1.jsonl")
    shard.write_bytes(
        _line({"header": {**_header(eval_id, arm, result_key), "shard": 1}})
        + _line({"rid": "other|first", "id": "other", "pass": "first"})
    )
    score = base.parent / f"{base.stem}.scores" / "exact@v1.jsonl"
    score.parent.mkdir()
    score.write_bytes(
        _line({"header": {"format": "kvt-scores-v1", "result_key": result_key, "scorer": "exact@v1"}})
        + _line({"rid": "item|first|sha", "score": 1.0})
    )
    return base


def _roots(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    lambda_native_root = tmp_path / "lambda_native"
    lambda_mapped_root = tmp_path / "lambda_mapped"
    runpod_aux_root = tmp_path / "runpod_aux"
    runpod_root = tmp_path / "runpod"
    roots = {
        "lambda_native": lambda_native_root,
        "lambda_mapped": lambda_mapped_root,
        "runpod_aux": runpod_aux_root,
        "runpod": runpod_root,
    }
    for cell in requested_cells():
        _write_cell(roots[cell.provider], cell.eval_id, cell.arm)
    return lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root


def _digests(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_requested_cells_match_the_provider_workload_partition() -> None:
    cells = requested_cells()
    selected = {(cell.provider, cell.eval_id, cell.arm) for cell in cells}

    expected = {
        *(("lambda_native", eval_id, NATIVE_ARM) for eval_id in LAMBDA_NATIVE_EVALS),
        *(
            ("lambda_mapped", eval_id, arm)
            for eval_id in LAMBDA_MAPPED_EVALS
            for arm in GENERIC_TASK_MAPPED_ARMS
        ),
        *(
            ("runpod_aux", eval_id, arm)
            for eval_id in RUNPOD_AUX_MAPPED_EVALS
            for arm in GENERIC_TASK_MAPPED_ARMS
        ),
        *(("runpod", eval_id, BCB_MAPPED_ARM) for eval_id in ALL_EVALS),
        *(
            ("runpod", eval_id, arm)
            for eval_id in RUNPOD_NATIVE_EVALS
            for arm in GENERIC_TASK_MAPPED_ARMS
        ),
        *(("runpod", eval_id, NATIVE_ARM) for eval_id in RUNPOD_NATIVE_EVALS),
    }
    assert len(cells) == len(selected) == len(expected) == 52
    assert selected == expected
    assert {
        provider: sum(cell.provider == provider for cell in cells)
        for provider in ("lambda_native", "lambda_mapped", "runpod_aux", "runpod")
    } == {
        "lambda_native": 11,
        "lambda_mapped": 12,
        "runpod_aux": 10,
        "runpod": 19,
    }


def test_curates_exact_provider_cells_deterministically_and_read_only(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    before = {
        "lambda_native": _digests(lambda_native_root),
        "lambda_mapped": _digests(lambda_mapped_root),
        "runpod_aux": _digests(runpod_aux_root),
        "runpod": _digests(runpod_root),
    }
    manifests = []

    for name in ("first", "second"):
        destination = tmp_path / name
        manifests.append(
            curate(
                lambda_native_root=lambda_native_root,
                lambda_mapped_root=lambda_mapped_root,
                runpod_aux_root=runpod_aux_root,
                runpod_root=runpod_root,
                destination=destination,
            )
        )
        assert len(manifests[-1]["cells"]) == len(requested_cells())
        assert (destination / "curation-manifest.json").is_file()
        for cell in manifests[-1]["cells"]:
            assert len(cell["artifacts"]) == 3
            for artifact in cell["artifacts"]:
                assert (destination / artifact["path"]).is_file()

    assert manifests[0] == manifests[1]
    assert before == {
        "lambda_native": _digests(lambda_native_root),
        "lambda_mapped": _digests(lambda_mapped_root),
        "runpod_aux": _digests(runpod_aux_root),
        "runpod": _digests(runpod_root),
    }


def test_ignores_valid_overlapping_cells_from_unowned_provider(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    lambda_cell = requested_cells()[0]
    lambda_mapped_cell = next(cell for cell in requested_cells() if cell.provider == "lambda_mapped")
    runpod_aux_cell = next(cell for cell in requested_cells() if cell.provider == "runpod_aux")
    runpod_cell = next(cell for cell in requested_cells() if cell.provider == "runpod")
    _write_cell(runpod_root, lambda_cell.eval_id, lambda_cell.arm, suffix="-cached")
    _write_cell(runpod_aux_root, lambda_mapped_cell.eval_id, lambda_mapped_cell.arm, suffix="-cached")
    _write_cell(lambda_native_root, runpod_aux_cell.eval_id, runpod_aux_cell.arm, suffix="-cached")
    _write_cell(runpod_root, runpod_aux_cell.eval_id, runpod_aux_cell.arm, suffix="-cached")
    _write_cell(lambda_mapped_root, runpod_cell.eval_id, runpod_cell.arm, suffix="-cached")
    _write_cell(runpod_aux_root, runpod_cell.eval_id, runpod_cell.arm, suffix="-cached")

    destination = tmp_path / "curated"
    manifest = curate(
        lambda_native_root=lambda_native_root,
        lambda_mapped_root=lambda_mapped_root,
        runpod_aux_root=runpod_aux_root,
        runpod_root=runpod_root,
        destination=destination,
    )

    assert len(manifest["cells"]) == len(requested_cells())
    selected = {(cell["provider"], cell["eval_id"], cell["arm"]) for cell in manifest["cells"]}
    assert ("lambda_native", lambda_cell.eval_id, lambda_cell.arm) in selected
    assert ("lambda_mapped", lambda_mapped_cell.eval_id, lambda_mapped_cell.arm) in selected
    assert ("runpod_aux", runpod_aux_cell.eval_id, runpod_aux_cell.arm) in selected
    assert ("runpod", runpod_cell.eval_id, runpod_cell.arm) in selected


def test_rejects_duplicate_requested_cell_without_publishing(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    cell = requested_cells()[0]
    _write_cell(lambda_native_root, cell.eval_id, cell.arm, suffix="-duplicate")
    destination = tmp_path / "curated"

    with pytest.raises(CurationError, match="duplicate requested cell"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=destination,
        )
    assert not destination.exists()


def test_rejects_missing_requested_cell_without_publishing(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    first = requested_cells()[0]
    base = lambda_native_root / "results" / first.eval_id.replace("@", "-") / "native-receiver.jsonl"
    base.unlink()
    destination = tmp_path / "curated"

    with pytest.raises(CurationError, match="missing requested cells"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=destination,
        )
    assert not destination.exists()


def test_rejects_symlink_and_torn_rowlog_without_publishing(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    linked = lambda_native_root / "results" / "linked.jsonl"
    linked.symlink_to(next((lambda_native_root / "results").rglob("*.jsonl")))
    destination = tmp_path / "curated-link"
    with pytest.raises(CurationError, match="refusing symlink"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=destination,
        )
    assert not destination.exists()

    linked.unlink()
    base = next(path for path in (runpod_root / "results").rglob("*.jsonl") if ".shard" not in path.name and ".scores" not in path.parts)
    base.write_bytes(base.read_bytes().rstrip(b"\n"))
    destination = tmp_path / "curated-torn"
    with pytest.raises(CurationError, match="incomplete KVT RowLog"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=destination,
        )
    assert not destination.exists()


def test_rejects_score_key_mismatch_and_existing_destination(tmp_path: Path) -> None:
    lambda_native_root, lambda_mapped_root, runpod_aux_root, runpod_root = _roots(tmp_path)
    score = next((runpod_root / "results").rglob("*.scores/*.jsonl"))
    score.write_bytes(_line({"header": {"format": "kvt-scores-v1", "result_key": "wrong"}}))
    with pytest.raises(CurationError, match="score/result key mismatch"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=tmp_path / "curated",
        )

    destination = tmp_path / "existing"
    destination.mkdir()
    with pytest.raises(CurationError, match="destination already exists"):
        curate(
            lambda_native_root=lambda_native_root,
            lambda_mapped_root=lambda_mapped_root,
            runpod_aux_root=runpod_aux_root,
            runpod_root=runpod_root,
            destination=destination,
        )
