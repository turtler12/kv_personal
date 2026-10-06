from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("train_fit_builder", HERE / "build_bundle.py")
assert SPEC and SPEC.loader
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


def flags() -> dict[str, bool]:
    return dict(builder.FLAGS)


def local_binding(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": builder.sha256(path),
    }


def fixture(tmp_path: Path) -> Path:
    root = tmp_path / "qwen-granite-1536-train-fit-v1"
    root.mkdir()
    for name, relative in builder.STAGED.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            path.write_text("{}")
        else:
            path.write_text(name)
    acceptance = {
        "schema": "qwen-granite-1536-train-fit-data-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_TRAIN_FIT_COHORT",
        "approved": True,
        "cases": 64,
        "training_only": True,
        "selection": local_binding(root / "data-v1/selection-v1.json"),
        "operative_source_manifest": local_binding(
            root / "data-v1/operative-source-manifest-v1.json"
        ),
        "dependencies": local_binding(root / "data-v1/dependency-bindings-v1.json"),
        **flags(),
    }
    (root / "data-v1/data-independent-acceptance-v1.json").write_text(
        json.dumps(acceptance)
    )
    base = tmp_path / "qwen-granite-coverage-960-v1" / "evaluation-v1"
    base.mkdir(parents=True)
    shutil.copyfile(HERE.parent / "qwen-granite-coverage-960-v1/evaluation-v1/eval_phase.py", base / "eval_phase.py")
    shutil.copyfile(HERE.parent / "qwen-granite-coverage-960-v1/evaluation-v1/protocol-gh200-v1.json", base / "protocol-gh200-v1.json")
    review = {
        "schema": "qwen-granite-1536-train-fit-code-review/v1",
        "verdict": "APPROVE_FIXED_TRAIN_FIT_RUNTIME",
        "approved": True,
        "driver": local_binding(root / "train_fit_phase.py"),
        "launcher": local_binding(root / "launch_evaluation.py"),
        "collector": local_binding(root / "collect_train_fit.py"),
        "comparator": local_binding(root / "compare_train_fit.py"),
        "plan": local_binding(root / "PLAN.md"),
        "prospective_inputs": local_binding(root / "prospective-inputs-v1.json"),
        "data_acceptance": local_binding(
            root / "data-v1/data-independent-acceptance-v1.json"
        ),
        "base_driver": local_binding(base / "eval_phase.py"),
        "base_config": local_binding(base / "protocol-gh200-v1.json"),
        **flags(),
    }
    (root / "train-fit-code-review-v1.json").write_text(json.dumps(review))
    return root


def actual_data_fixture(tmp_path: Path) -> Path:
    root = tmp_path / "qwen-granite-1536-train-fit-v1"
    root.mkdir()
    for name, relative in builder.STAGED.items():
        if name == "train-fit-code-review-v1.json":
            continue
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / relative, target)
    base = tmp_path / "qwen-granite-coverage-960-v1" / "evaluation-v1"
    base.mkdir(parents=True)
    shutil.copyfile(
        HERE.parent / "qwen-granite-coverage-960-v1/evaluation-v1/eval_phase.py",
        base / "eval_phase.py",
    )
    shutil.copyfile(
        HERE.parent
        / "qwen-granite-coverage-960-v1/evaluation-v1/protocol-gh200-v1.json",
        base / "protocol-gh200-v1.json",
    )
    review = {
        "schema": "qwen-granite-1536-train-fit-code-review/v1",
        "verdict": "APPROVE_FIXED_TRAIN_FIT_RUNTIME",
        "approved": True,
        "driver": local_binding(root / "train_fit_phase.py"),
        "launcher": local_binding(root / "launch_evaluation.py"),
        "collector": local_binding(root / "collect_train_fit.py"),
        "comparator": local_binding(root / "compare_train_fit.py"),
        "plan": local_binding(root / "PLAN.md"),
        "prospective_inputs": local_binding(root / "prospective-inputs-v1.json"),
        "data_acceptance": local_binding(
            root / "data-v1/data-independent-acceptance-v1.json"
        ),
        "base_driver": local_binding(base / "eval_phase.py"),
        "base_config": local_binding(base / "protocol-gh200-v1.json"),
        **flags(),
    }
    (root / "train-fit-code-review-v1.json").write_text(json.dumps(review))
    return root


def test_actual_build_passes_frozen_transport_local_bundle(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    result = builder.build(root)
    assert 3 <= result["files"] <= 40
    transport_path = HERE.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    spec = importlib.util.spec_from_file_location("frozen_transport_test", transport_path)
    assert spec and spec.loader
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    setattr(transport, "ROOT", root)
    setattr(transport, "REMOTE_ROOT", builder.REMOTE_ROOT)
    setattr(transport, "REMOTE_CODE", builder.REMOTE_CODE)
    manifest, manifest_sha, archive_sha, config_sha = transport._local_bundle("gh200")
    assert manifest_sha == result["manifest_sha256"]
    assert archive_sha == result["archive_sha256"]
    assert config_sha == result["config_sha256"]
    assert manifest["contains_tensors"] is False


def test_real_frozen_data_and_acceptance_build_transport_roundtrip(
    tmp_path: Path,
) -> None:
    root = actual_data_fixture(tmp_path)
    result = builder.build(root)
    transport_path = HERE.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    spec = importlib.util.spec_from_file_location("actual_train_fit_transport", transport_path)
    assert spec and spec.loader
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    setattr(transport, "ROOT", root)
    setattr(transport, "REMOTE_ROOT", builder.REMOTE_ROOT)
    setattr(transport, "REMOTE_CODE", builder.REMOTE_CODE)
    manifest, manifest_sha, archive_sha, config_sha = transport._local_bundle("gh200")
    assert manifest_sha == result["manifest_sha256"]
    assert archive_sha == result["archive_sha256"]
    assert config_sha == result["config_sha256"]
    assert manifest["files"]["data-independent-acceptance-v1.json"]["sha256"] == (
        "d49be7a047be23e1c85b22e65f1159de4469f061d4547d3f6386d2465e333f87"
    )


def test_build_is_closed_without_independent_data_acceptance(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    (root / "data-v1/data-independent-acceptance-v1.json").unlink()
    with pytest.raises(FileNotFoundError):
        builder.build(root)


def test_transport_rejects_archive_drift(tmp_path: Path) -> None:
    root = fixture(tmp_path)
    builder.build(root)
    with (root / "upload-v1/PLAN.md").open("a") as stream:
        stream.write("drift")
    path = HERE.parent / "qwen-phi-pre-keynorm-cuda-reference-v1/operate.py"
    spec = importlib.util.spec_from_file_location("frozen_transport_drift", path)
    assert spec and spec.loader
    transport = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transport)
    setattr(transport, "ROOT", root)
    setattr(transport, "REMOTE_ROOT", builder.REMOTE_ROOT)
    setattr(transport, "REMOTE_CODE", builder.REMOTE_CODE)
    with pytest.raises(ValueError, match="staged file binding mismatch"):
        transport._local_bundle("gh200")
