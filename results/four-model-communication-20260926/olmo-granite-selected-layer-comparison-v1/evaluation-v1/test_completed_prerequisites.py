"""Exercise the real builder with completed, accepted local phase evidence."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def test_completed_phase_inputs_build_a_concrete_protocol() -> None:
    spec = importlib.util.spec_from_file_location("completed_inputs_builder", HERE / "build_bundle.py")
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    files = builder.inputs()
    config = builder.protocol(files)
    baseline = json.loads(files["baseline_evaluation_config"].read_bytes())
    assert config["manifest"]["sha256"] == baseline["manifest"]["sha256"]
    assert config["manifest"]["bytes"] == baseline["manifest"]["bytes"]
    assert len(json.loads(files["fresh_dev_cases"].read_bytes())["cases"]) == 64
    for name, path in files.items():
        raw = path.read_bytes()
        assert config[name]["bytes"] == len(raw)
        assert config[name]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert len(config["primary_mapping"]) == 40
    assert config["flags"] == builder.FLAGS
    for name, path in builder.helper_sources(baseline).items():
        assert config["helpers"][name]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        if name != "selected_layer_training":
            assert config["helpers"][name]["sha256"] == baseline["helpers"][name]["sha256"]
