from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    builder = load("cache_supervision_builder_test", ROOT / "build_bundle.py")
    old = json.loads((builder.PREDECESSOR / "protocol-h100-v1.json").read_text())
    root = tmp_path / "study/training-v1"
    root.mkdir(parents=True)
    previous = tmp_path / "predecessor"
    previous.mkdir()
    (previous / "protocol-h100-v1.json").write_text(json.dumps(old))
    (root.parent / "data-v1").mkdir()
    # Local package mechanics are exercised without claiming these synthetic
    # review/cohort files are scientific authorization; inputs() is bypassed.
    for name in builder.FILES:
        (root / name).write_text("# bounded package fixture\n")
    for path in [root / "code-review-v1.json", root.parent / "prospective-inputs-v1.json",
                 root.parent / "prospective-plan-review-v1.json",
                 root.parent / "data-v1/fresh-dev-cases-v1.json",
                 root.parent / "data-v1/fresh-dev-independent-acceptance-v1.json"]:
        path.write_text("{}")
    (root.parent / "PLAN.md").write_text("Synthetic transport fixture only\n")
    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "STUDY", root.parent)
    monkeypatch.setattr(builder, "PREDECESSOR", previous)
    monkeypatch.setattr(builder, "inputs", lambda: {"predecessor": old,
        "payloads": {name: path.read_bytes() for name, path in builder.file_sources().items()}})
    return builder, root, old


def test_protocol_changes_only_frozen_intervention_fields(fixture) -> None:
    builder, _, old = fixture
    before = copy.deepcopy(old)
    new, files = builder.protocol(builder.inputs())
    assert old == before
    assert new["training"] == {**old["training"], "objective": "kl_cache"}
    assert new["helpers"]["objective_switch"]["path"].endswith("/code-v1/objective_switch.py")
    unchanged = set(old) - {"schema", "helpers", "fresh_dev_acceptance", "fresh_dev_cases",
                            "prospective_inputs", "plan", "plan_approval", "code", "output_root",
                            "timeout_seconds", "inner_timeout_seconds", "training"}
    assert all(new[key] == old[key] for key in unchanged)
    assert set(new) - set(old) == {"predecessor_config"}
    assert {key: value for key, value in new["helpers"].items() if key != "objective_switch"} == {
        key: value for key, value in old["helpers"].items() if key != "objective_switch"}
    assert new["timeout_seconds"] == 5400 and new["inner_timeout_seconds"] == 5280
    assert all(Path(name).suffix in {".py", ".json", ".md"} for name in files)


def test_actual_archive_roundtrip_through_frozen_upload_transport(fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    builder, root, _ = fixture
    result = builder.build()
    operator = load("cache_supervision_operator_test", ROOT / "operate.py")
    transport = operator.transport()
    monkeypatch.setattr(transport, "ROOT", root)
    manifest, _, _, config_hash = transport._local_bundle("h100")
    assert len(manifest["files"]) == result["files"] == 12
    assert config_hash == result["config"]["sha256"]
    assert "objective_switch.py" in manifest["files"]
    assert manifest["contains_tensors"] is False
    with pytest.raises(FileExistsError):
        builder.build()
    (root / "upload-v1/objective_switch.py").write_text("# same path, changed bytes\n")
    with pytest.raises(ValueError, match="staged file binding mismatch"):
        transport._local_bundle("h100")


def test_metadata_binding_rejects_tensor_and_symlink(tmp_path: Path) -> None:
    builder = load("cache_supervision_builder_rejection", ROOT / "build_bundle.py")
    tensor = tmp_path / "historical.pt"
    tensor.write_bytes(b"unread tensor fixture")
    link = tmp_path / "metadata.json"
    link.symlink_to(tensor)
    for path in (tensor, link):
        with pytest.raises(ValueError, match="regular metadata"):
            builder.bind(path)


def test_atomic_replacement_during_snapshot_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load("cache_supervision_snapshot_race", ROOT / "build_bundle.py")
    path = tmp_path / "input.json"
    replacement = tmp_path / "replacement.json"
    path.write_bytes(b'{"value":1}')
    replacement.write_bytes(b'{"value":2}')
    original = builder.os.fstat
    calls = 0
    def replace_after_read(descriptor):
        nonlocal calls
        calls += 1
        result = original(descriptor)
        if calls == 2:
            replacement.replace(path)
        return result
    monkeypatch.setattr(builder.os, "fstat", replace_after_read)
    with pytest.raises(ValueError, match="changed during read"):
        builder.read_bound(path)


def test_packaging_uses_verified_snapshots_after_path_replacement(fixture, monkeypatch: pytest.MonkeyPatch) -> None:
    builder, root, _ = fixture
    frozen = builder.inputs()
    original = frozen["payloads"]["objective_switch.py"]
    (root / "objective_switch.py").write_bytes(b"x" * len(original))
    monkeypatch.setattr(builder, "inputs", lambda: frozen)
    result = builder.build()
    assert (root / "upload-v1/objective_switch.py").read_bytes() == original
    manifest = json.loads((root / "upload-manifest-v1.json").read_text())
    assert manifest["files"]["objective_switch.py"] == builder.binding(original, builder.REMOTE / "objective_switch.py")
    assert result["files"] == 12
