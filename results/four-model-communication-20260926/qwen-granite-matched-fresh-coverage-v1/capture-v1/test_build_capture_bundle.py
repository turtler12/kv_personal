from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


builder = load(HERE / "build_capture_bundle.py", "matched_capture_builder_tested")
fixtures = load(HERE / "test_capture_phase.py", "matched_capture_builder_fixtures")


def setup_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    study = tmp_path / "study"
    phase = study / "capture-v1"
    phase.mkdir(parents=True)
    original = builder.STUDY
    data_dir = study / "data-v1"
    _, cases = fixtures.fixture(data_dir)
    for name in (
        "PLAN.md",
        "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json",
    ):
        (study / name).write_bytes((original / name).read_bytes())
    for name in builder.REVIEWED:
        # Only the reviewed capture producer is executed. Other files are bound
        # byte payloads so this fixture cannot depend on unfinished sibling work.
        raw = (HERE / name).read_bytes() if (HERE / name).exists() else b"# fixture\n"
        (phase / name).write_bytes(raw)
    monkeypatch.setattr(builder, "ROOT", phase)
    monkeypatch.setattr(builder, "STUDY", study)
    review = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-code-review/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_IMPLEMENTATION",
        "approved": True,
        "files": {
            name: builder.read_bound(phase / name)[1] for name in builder.REVIEWED
        },
        **builder.FLAGS,
    }
    (phase / "code-review-v1.json").write_text(json.dumps(review))
    return cases


def test_read_bound_rejects_symlink(tmp_path: Path) -> None:
    path = tmp_path / "real.json"
    path.write_bytes(b"{}")
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular"):
        builder.read_bound(link)


def test_exact_1024_case_payload_and_capture_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = setup_bundle(tmp_path, monkeypatch)
    resolved = builder.inputs()
    config, files = builder.protocol(resolved)
    assert config["capture"]["total_cases"] == 1024
    assert config["capture"]["training_cases"] == 960
    assert config["capture"]["dev_cases"] == 64
    assert config["capture"]["reused_cases"] == 0
    assert (config["timeout_seconds"], config["inner_timeout_seconds"]) == (3600, 3480)
    assert config["tensor_budget"]["source_files"] == 1024
    assert (
        config["tensor_budget"]["source_raw_bytes"]
        == cases["projected_source_capture_raw_bytes"]
    )
    assert set(config["code"]) == {"driver", "launcher", "collector"}
    assert len(files) == 11
    assert config["flags"] == builder.FLAGS
    assert config["capture"]["recipient_forward_allowed"] is False


def test_missing_independent_acceptance_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_bundle(tmp_path, monkeypatch)
    (builder.STUDY / "data-v1/data-independent-acceptance-v1.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        builder.inputs()


def test_changed_code_after_review_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_bundle(tmp_path, monkeypatch)
    (builder.ROOT / "launch_capture.py").write_bytes(b"# changed\n")
    with pytest.raises(ValueError, match="code changed"):
        builder.inputs()


def test_case_snapshot_survives_post_read_atomic_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = setup_bundle(tmp_path, monkeypatch)
    target = builder.STUDY / "data-v1/cases-v1.json"
    original_read = builder.read_bound
    reads = []

    def replacing_read(path: Path):
        raw, record = original_read(path)
        if path == target:
            reads.append(path)
            replacement = path.with_suffix(".new")
            replacement.write_bytes(b"{}" + b" " * (len(raw) - 2))
            replacement.replace(path)
        return raw, record

    monkeypatch.setattr(builder, "read_bound", replacing_read)
    resolved = builder.inputs()
    assert resolved["cases"] == cases
    assert json.loads(resolved["payloads"]["cases-v1.json"]) == cases
    assert len(reads) == 1
    assert json.loads(target.read_bytes()) == {}


def test_capacity_shrink_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_bundle(tmp_path, monkeypatch)
    resolved = builder.inputs()
    bad = copy.deepcopy(resolved)
    bad["cases"]["storage_projection"]["minimum_free_bytes"] -= 1
    with pytest.raises(ValueError, match="capacity"):
        builder.protocol(bad)


def test_built_archive_is_exact_metadata_only_and_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_bundle(tmp_path, monkeypatch)
    built = builder.build()
    assert built["files"] == 12
    manifest = json.loads((builder.ROOT / "upload-manifest-v1.json").read_bytes())
    assert manifest["contains_tensors"] is False
    with tarfile.open(builder.ROOT / "code-config-data-v1.tar.gz", "r:gz") as archive:
        assert {m.name for m in archive.getmembers()} == set(manifest["files"])
        for member in archive.getmembers():
            assert member.isfile()
            stream = archive.extractfile(member)
            assert stream is not None
            raw = stream.read()
            assert (
                builder.binding(raw, builder.REMOTE / member.name)
                == manifest["files"][member.name]
            )
            assert (builder.ROOT / "upload-v1" / member.name).read_bytes() == raw
    with pytest.raises(FileExistsError):
        builder.build()


def test_actual_builder_protocol_reaches_launcher_pre_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup_bundle(tmp_path, monkeypatch)
    config, files = builder.protocol(builder.inputs())
    code = tmp_path / "remote-code-fixture"
    code.mkdir()
    for name, raw in files.items():
        (code / name).write_bytes(raw)
    launcher = load(code / "launch_capture.py", "matched_capture_built_launcher")
    for key, name in (
        ("driver", "capture_phase.py"),
        ("launcher", "launch_capture.py"),
    ):
        config["code"][key] = builder.binding(files[name], code / name)
    config_path = code / "protocol-gh200-v1.json"
    raw = (json.dumps(config) + "\n").encode()
    config_path.write_bytes(raw)
    digest = builder.binding(raw, config_path)["sha256"]
    observed = []

    def fake_execute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["pre_spawn"]()
        observed.append((args, kwargs))
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", fake_execute)
    launcher.main(
        ["--config", str(config_path), "--config-sha256", digest, "--monitor"]
    )
    assert len(observed) == 1
    assert observed[0][1]["timeout_seconds"] == 3600
    assert observed[0][0][0][1] == str(code / "capture_phase.py")
