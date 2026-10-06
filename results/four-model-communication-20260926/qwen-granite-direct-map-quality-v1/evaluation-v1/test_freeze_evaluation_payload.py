from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tarfile
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup(tmp_path: Path) -> Any:
    freezer = load(HERE / "freeze_evaluation_payload.py", "freezer_test")
    builder = load(HERE / "build_evaluation_bundle.py", "builder_test")
    fixtures = load(HERE / "test_build_evaluation_bundle.py", "builder_fixtures")
    files = fixtures.fixture(builder)
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    paths = {name: input_dir / name for name in files}
    for name, raw in files.items():
        paths[name].write_bytes(raw)
    builder_raw = (HERE / "build_evaluation_bundle.py").read_bytes()
    builder_raw += (
        "\ndef file_sources():\n    return {key: Path(value) for key, value in "
        + repr({k: str(v) for k, v in paths.items()})
        + ".items()}\n"
    ).encode()
    (tmp_path / "build_evaluation_bundle.py").write_bytes(builder_raw)
    (tmp_path / "test_build_evaluation_bundle.py").write_bytes(b"# fixture test\n")
    (tmp_path / "operate_evaluation.py").write_bytes(b"# operator fixture\n")

    def record(path: Path) -> dict[str, Any]:
        return freezer.binding(path.read_bytes(), path)

    builder_review = dict(
        schema="qwen-granite-direct-map-quality-evaluation-component-code-review/v1",
        verdict="APPROVE_IN_MEMORY_PAIRED_EVALUATION_BUILDER",
        approved=True,
        reviewed_by="/root/local_probe_review",
        files={
            name: record(tmp_path / name)
            for name in (
                "build_evaluation_bundle.py",
                "test_build_evaluation_bundle.py",
            )
        },
        **freezer.FLAGS,
    )
    code_review = dict(
        schema="qwen-granite-direct-map-quality-evaluation-code-review/v1",
        verdict="APPROVE_FIXED_PAIRED_DIRECT_MAP_EVALUATION_CODE",
        approved=True,
        reviewed_by="/root/local_probe_review",
        files={
            name: record(
                tmp_path / name if name == "operate_evaluation.py" else paths[name]
            )
            for name in freezer.REVIEW_NAMES
        },
        **freezer.FLAGS,
    )
    (tmp_path / "builder-code-review-v1.json").write_bytes(
        freezer.encoded(builder_review)
    )
    (tmp_path / "evaluation-code-review-v1.json").write_bytes(
        freezer.encoded(code_review)
    )
    freezer.ROOT = tmp_path
    return freezer


def test_freeze_actual_builder_output_and_refuse_repeat(tmp_path: Path) -> None:
    freezer = setup(tmp_path)
    freezer.main()
    manifest = json.loads((tmp_path / "upload-manifest-v1.json").read_bytes())
    assert manifest["schema"] == "selected-layer-upload/v1"
    assert len(manifest["files"]) == 27
    assert manifest["contains_tensors"] is False
    assert all(manifest[key] is False for key in freezer.FLAGS)
    with tarfile.open(tmp_path / "code-config-data-v1.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == set(manifest["files"])
        for name, record in manifest["files"].items():
            source = archive.extractfile(name)
            assert source is not None
            raw = source.read()
            assert raw == (tmp_path / "upload-v1" / name).read_bytes()
            assert freezer.binding(raw, Path(record["path"])) == record
    original = (tmp_path / "bundle-receipt-v1.json").read_bytes()
    with pytest.raises(FileExistsError):
        freezer.main()
    assert (tmp_path / "bundle-receipt-v1.json").read_bytes() == original


def test_tampered_reviewed_driver_cannot_publish(tmp_path: Path) -> None:
    freezer = setup(tmp_path)
    (tmp_path / "inputs/evaluate_phase.py").write_bytes(b"# changed after review\n")
    with pytest.raises(ValueError, match="reviewed evaluation bytes changed"):
        freezer.main()
    assert not (tmp_path / "upload-v1").exists()
    assert not (tmp_path / "bundle-receipt-v1.json").exists()


def test_changed_builder_is_rejected_before_execution(tmp_path: Path) -> None:
    freezer = setup(tmp_path)
    (tmp_path / "build_evaluation_bundle.py").write_bytes(
        b"raise RuntimeError('must not execute')\n"
    )
    with pytest.raises(ValueError, match="reviewed builder bytes changed"):
        freezer.main()
    assert not (tmp_path / "upload-v1").exists()
