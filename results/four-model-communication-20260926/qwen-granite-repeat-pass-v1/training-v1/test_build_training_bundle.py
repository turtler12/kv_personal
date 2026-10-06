from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("repeat_pass_builder_tested", HERE / "build_training_bundle.py")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(subject.encoded(value))


def accepted_metadata_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    study = tmp_path / "qwen-granite-repeat-pass-v1"
    root = study / "training-v1"
    root.mkdir(parents=True)
    for name in subject.REVIEWED_FILES:
        (root / name).write_bytes((HERE / name).read_bytes())
    for name in ("PLAN.md", "prospective-inputs-v1.json", "prospective-plan-review-v1.json"):
        (study / name).write_bytes((HERE.parent / name).read_bytes())
    cases = [{"id": f"synthetic-{i}", "article_sha256": f"{i + 1:064x}"} for i in range(64)]
    candidate = study / "data-v1/fresh-dev-cases-v1.json"
    write(candidate, {
        "schema": "qwen-granite-repeat-pass-fresh-dev-preparation/v1",
        "cases": cases, "case_ids": [row["id"] for row in cases],
        "case_ids_sha256": "a" * 64, **subject.FLAGS,
    })
    write(study / "data-v1/fresh-dev-independent-acceptance-v1.json", {
        "schema": "qwen-granite-repeat-pass-fresh-dev-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT", "approved": True,
        "final_dev_frozen": True, "cases": 64, "ordered_case_ids_sha256": "a" * 64,
        "candidate": subject.read_bound(candidate)[1], **subject.FLAGS,
    })
    write(root / "training-code-review-v1.json", {
        "schema": "qwen-granite-repeat-pass-training-code-review/v1",
        "verdict": "APPROVE_REPEAT_PASS_TRAINING_IMPLEMENTATION", "approved": True,
        "files": {name: subject.read_bound(root / name)[1] for name in subject.REVIEWED_FILES},
        **subject.FLAGS,
    })
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "STUDY", study)
    return root


def test_real_historical_metadata_protocol_and_verified_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = accepted_metadata_fixture(monkeypatch, tmp_path)
    original = subject.read_bound
    counts: dict[Path, int] = {}

    def metadata_only(path: Path) -> Any:
        assert path.suffix not in {".pt", ".safetensors", ".bin"}
        counts[path] = counts.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(subject, "read_bound", metadata_only)
    resolved = subject.inputs()
    assert set(counts.values()) == {1}
    config = subject.protocol(resolved)
    driver = load("repeat_pass_actual_driver_keys", HERE / "training_phase.py")
    assert set(config) == driver.TOP_KEYS
    assert config["training"]["prior_updates"] == 1536
    assert config["training"]["cumulative_updates"] == 2496
    assert config["starting_checkpoint"]["sha256"] == subject.START_SHA256
    assert config["cuda"]["external_owner_baseline"] == []
    # The build must use the resolved bytes without reopening the input paths.
    monkeypatch.setattr(subject, "inputs", lambda: resolved)
    (root / "training_phase.py").write_text("# changed after snapshot\n")
    receipt = subject.build()
    operator = load("repeat_pass_actual_transport", HERE / "operate_training.py")
    transport = operator.transport()
    transport.ROOT = root
    manifest, _, _, config_sha = transport._local_bundle("gh200")
    assert config_sha == receipt["config"]["sha256"]
    assert len(manifest["files"]) == receipt["files"] <= 40
    assert (root / "upload-v1/training_phase.py").read_bytes() == resolved["payload"]["training_phase.py"]
    with pytest.raises(FileExistsError):
        subject.build()


def test_missing_new_dev_acceptance_prevents_every_build_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = accepted_metadata_fixture(monkeypatch, tmp_path)
    (root.parent / "data-v1/fresh-dev-independent-acceptance-v1.json").unlink()
    with pytest.raises(ValueError, match="missing regular evidence"):
        subject.build()
    assert not (root / "upload-v1").exists()
    assert not (root / "protocol-gh200-v1.json").exists()


@pytest.mark.parametrize("mutation", ["cohort", "code", "plan", "acceptance"])
def test_changed_bound_inputs_stop_before_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    root = accepted_metadata_fixture(monkeypatch, tmp_path)
    if mutation == "code":
        (root / "training_phase.py").write_text("# changed\n")
    elif mutation == "plan":
        (root.parent / "PLAN.md").write_text("changed\n")
    else:
        name = "fresh-dev-cases-v1.json" if mutation == "cohort" else "fresh-dev-independent-acceptance-v1.json"
        path = root.parent / "data-v1" / name
        value = json.loads(path.read_text())
        if mutation == "cohort":
            value["cases"][0]["id"] = "changed"
        else:
            value["approved"] = False
        write(path, value)
    with pytest.raises(ValueError):
        subject.build()
    assert not (root / "upload-v1").exists()


def test_historical_paths_are_reused_without_new_training_selection() -> None:
    paths = subject.sources()
    assert paths["data"][0] == subject.REFERENCE / "data-v1/cases-v1.json"
    assert paths["training_source_manifest"][0] == subject.PRIOR / "training-source-manifest-v1.json"
    assert paths["source_manifest"][0].is_relative_to(subject.CAPTURE)
    assert paths["starting_checkpoint_metadata"][0].name == "adapter-endpoint-01536.json"
