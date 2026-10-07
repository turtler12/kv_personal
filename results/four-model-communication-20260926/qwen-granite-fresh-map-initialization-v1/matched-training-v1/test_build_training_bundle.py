from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "paired_builder", ROOT / "build_training_bundle.py"
)
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_actual_payload_uses_frozen_ancestry_and_exact_code_paths(monkeypatch):
    opened = []
    original = builder.os.open

    def metadata_only(path, *args, **kwargs):
        path = Path(path)
        assert path.suffix in {".json", ".jsonl", ".md", ".py"}
        assert not str(path).startswith("/home/ubuntu")
        opened.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(builder.os, "open", metadata_only)
    files, config = builder.prepare_payload()
    assert opened
    assert json.loads(files["protocol-gh200-v1.json"]) == config
    assert config["stage1_acceptance"]["sha256"] == builder.SCREEN_ACCEPTANCE_SHA
    assert config["stage1_config"]["sha256"] == builder.SCREEN_CONFIG_SHA
    assert config["reference_training_config"]["sha256"] == builder.REFERENCE_CONFIG_SHA
    assert config["output_root"] == builder.REMOTE + "/attempt-v1"
    for role, name in {
        "driver": "training_phase.py",
        "launcher": "bounded_launcher.py",
        "collector": "collect_training.py",
    }.items():
        assert config["code"][role] == builder.binding(
            files[name], builder.CODE + "/" + name
        )
    assert config["training"]["total_updates"] == 1920
    assert config["training"]["optimizer_state_resumed"] is False
    assert config["tensor_budget"]["new_tensor_files"] == 2
    assert config["tensor_budget"]["historical_tensor_files_hashed"] == 0
    assert len(config["helpers"]) == 10
    assert "objective_switch" not in config["helpers"]
    assert (
        config["fresh_dev_cohort"]["sha256"]
        == "c66dd295ce08778905c9a1b8a4f02f56137e8402960dbdcab9c44c5316ac6962"
    )
    assert all(value is False for value in config["flags"].values())


def test_tensor_path_is_rejected_before_open(monkeypatch):
    monkeypatch.setattr(
        builder.os, "open", lambda *args, **kwargs: pytest.fail("opened tensor")
    )
    with pytest.raises(ValueError, match="metadata/code"):
        builder.read(Path("historical.pt"))


def test_fixed_binding_rejects_changed_metadata(tmp_path):
    path = tmp_path / "input.json"
    path.write_bytes(b"{}")
    with pytest.raises(ValueError, match="Fixed input changed"):
        builder.bound(path, hashlib.sha256(b"different").hexdigest())


def test_read_rejects_symlink(tmp_path):
    original = tmp_path / "input.json"
    original.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(original)
    with pytest.raises(OSError):
        builder.read(link)
