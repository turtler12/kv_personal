import importlib.util
import json
from pathlib import Path
import sys

import pytest

P = Path(__file__).with_name("build_capture_bundle.py")
spec = importlib.util.spec_from_file_location("repeat_capture_builder_tested", P)
assert spec and spec.loader
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)


def test_read_bound_rejects_symlink(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="regular"):
        builder.read_bound(link)


def test_inputs_fail_closed_before_training_acceptance(monkeypatch, tmp_path):
    monkeypatch.setattr(builder, "STUDY", tmp_path)
    monkeypatch.setattr(builder, "TRAINING", tmp_path / "training-v1")
    with pytest.raises((FileNotFoundError, ValueError)):
        builder.inputs()


def test_protocol_is_exact_64_case_gh_contract(monkeypatch):
    cases = json.loads(
        (builder.STUDY / "data-v1/fresh-dev-cases-v1.json").read_text()
    )
    fit = {
        "helpers": {
            n: {"path": f"/remote/{n}.py", "bytes": 1, "sha256": "a" * 64}
            for n in builder.HELPERS
        },
        "manifest": {"path": "/remote/manifest.json", "bytes": 1, "sha256": "b" * 64},
        "cuda": {
            "allocator_limit_bytes": 44 << 30,
            "device": "cuda:0",
            "disk_reserve_bytes": 30 << 30,
            "external_owner_baseline": [],
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "minimum_free_bytes": 50 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_ceiling_bytes": 43 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "models": {
            "source": {
                "alias": "qwen3",
                "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
                "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
                "load_dtype": "float16",
                "execution_dtype": "float32",
            }
        },
    }
    names = builder.file_sources()
    payloads = {n: b"x" for n in names}
    config, files = builder.protocol({"fit": fit, "cases": cases, "payloads": payloads})
    assert config["worker_id"] == "gh200"
    assert (config["timeout_seconds"], config["inner_timeout_seconds"]) == (900, 780)
    assert config["capture"]["total_cases"] == config["capture"]["dev_cases"] == 64
    assert config["capture"]["training_cases"] == 0
    assert config["capture"]["recipient_forward_allowed"] is False
    assert config["tensor_budget"]["new_files"] == 64
    raw = sum(
        row["render_checks"]["qwen3"]["prefix_tokens"] for row in cases["cases"]
    ) * 36 * 2048 * 4
    assert config["tensor_budget"]["serialized_bytes_maximum"] == (
        raw * 11 + 9
    ) // 10 + 64 * (2 << 20)
    assert files == payloads

    phase_spec = importlib.util.spec_from_file_location(
        "repeat_capture_phase_from_builder", builder.ROOT / "capture_phase.py"
    )
    assert phase_spec and phase_spec.loader
    phase = importlib.util.module_from_spec(phase_spec)
    sys.modules[phase_spec.name] = phase
    phase_spec.loader.exec_module(phase)
    monkeypatch.setattr(phase, "check", lambda _value: builder.ROOT / "capture_phase.py")
    phase.validate_config(config)
