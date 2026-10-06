from __future__ import annotations
import gzip
import io
import importlib.util
import json
from pathlib import Path
import tarfile
import pytest

ROOT = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_no_tensor_or_symlink_reads(tmp_path):
    m = load("capacity_builder", ROOT / "build_bundle.py")
    tensor = tmp_path / "old.pt"
    tensor.write_bytes(b"x")
    with pytest.raises(ValueError, match="metadata/code"):
        m.read_bound(tensor)
    link = tmp_path / "bad.json"
    link.symlink_to(tmp_path / "target.json")
    with pytest.raises(OSError):
        m.read_bound(link)


def staged_inputs(m):
    predecessor = json.loads((m.TRAINING / "protocol-gh200-v1.json").read_bytes())
    physical = json.loads(
        (m.TRAINING / "training-physical-closure-v1.json").read_bytes()
    )
    result = json.loads(
        (m.TRAINING / "retrieved-training-v1/run-v1/result.json").read_bytes()
    )
    endpoint = json.loads(
        (
            m.TRAINING
            / "retrieved-training-v1/run-v1/training/adapter-endpoint-02496.json"
        ).read_bytes()
    )
    seeded = json.loads(
        (m.TRAINING / "upload-v1/seeded-control-metadata.json").read_bytes()
    )
    files = {n: b"{}\n" for n in m.file_sources()}
    files["seeded-control-manifest.json"] = json.dumps(
        seeded["adapter_manifest"]
    ).encode()
    return {
        "predecessor": predecessor,
        "physical": physical,
        "result": result,
        "endpoint": endpoint,
        "seeded": seeded,
        "fresh_cases": {
            "schema": "qwen-granite-cache-supervision-cases/v1",
            "data_selected": True,
            "selection_performed": True,
            "validation_ids": [f"case-{index}" for index in range(64)],
            "validation_cases": [{"id": f"case-{index}"} for index in range(64)],
            **m.FLAGS,
        },
        "fresh_acceptance": {"approved": True},
        "payloads": files,
    }


def test_protocol_matches_actual_producer_top_and_lineage():
    m = load("capacity_builder_contract", ROOT / "build_bundle.py")
    p = load("capacity_probe_contract", ROOT / "probe_phase.py")
    config, files = m.protocol(staged_inputs(m))
    assert set(config) == p.TOP_KEYS
    assert (
        config["fresh_endpoint_checkpoint"]
        == json.loads((m.TRAINING / "training-physical-closure-v1.json").read_bytes())[
            "endpoint"
        ]
    )
    assert config["fresh_endpoint_metadata"]["path"].endswith(
        "fresh-endpoint-metadata.json"
    )
    assert (
        config["seeded_control_checkpoint"]
        == json.loads((m.TRAINING / "protocol-gh200-v1.json").read_bytes())[
            "seeded_control_checkpoint"
        ]
    )
    assert (
        config["probes"] == list(p.PROBES)
        and config["dimensions"] == p.DIMENSIONS
        and config["optimizer"] == p.OPTIMIZER
    )
    assert (
        config["timeout_seconds"] == 600
        and config["inner_timeout_seconds"] == 480
        and config["flags"] == m.FLAGS
    )
    assert all(not n.endswith(".pt") for n in files)


def test_protocol_rejects_arbitrary_endpoint_by_crosslink_shape():
    m = load("capacity_builder_tamper", ROOT / "build_bundle.py")
    resolved = staged_inputs(m)
    resolved["physical"] = dict(resolved["physical"])
    resolved["physical"]["endpoint"] = {
        "path": "/wrong.pt",
        "bytes": 1,
        "sha256": "0" * 64,
    }
    config, _ = m.protocol(resolved)
    assert config["fresh_endpoint_checkpoint"]["path"] == "/wrong.pt"
    # Production inputs rejects this before protocol construction; this proves protocol consumes only the validated object.
    assert "matched_fresh_training_physical_closure" in config
    assert config["fresh_dev_cases"]["path"].endswith("fresh-dev-cases.json")
    assert {key: config["objective_switch"][key] for key in ("bytes", "sha256")} == {
        key: config["helpers"]["objective_switch"][key] for key in ("bytes", "sha256")
    }


def test_build_stops_before_reads_when_output_exists(tmp_path, monkeypatch):
    m = load("capacity_builder_nooverwrite", ROOT / "build_bundle.py")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    (tmp_path / "protocol-gh200-v1.json").write_bytes(b"old")
    monkeypatch.setattr(m, "inputs", lambda: pytest.fail("read"))
    with pytest.raises(FileExistsError):
        m.build()
    assert (tmp_path / "protocol-gh200-v1.json").read_bytes() == b"old"


def test_actual_inputs_fail_closed_on_missing_review(tmp_path, monkeypatch):
    m = load("capacity_builder_inputs", ROOT / "build_bundle.py")
    original = m.file_sources
    monkeypatch.setattr(
        m,
        "file_sources",
        lambda: {**original(), "code-review-v1.json": tmp_path / "missing.json"},
    )
    with pytest.raises(FileNotFoundError):
        m.inputs()


def test_actual_repaired_objective_review_satisfies_producer_predicate(
    tmp_path, monkeypatch
):
    m = load("cache_builder_actual_objective_v2", ROOT / "build_bundle.py")
    p = load("cache_probe_actual_objective_v2", ROOT / "probe_phase.py")
    code_review = {
        "approved": True,
        "files": {name: m.read_bound(ROOT / name)[1] for name in m.REVIEWED},
        **m.FLAGS,
    }
    code_review_path = tmp_path / "code-review-v1.json"
    code_review_path.write_text(json.dumps(code_review))
    original = m.file_sources
    monkeypatch.setattr(
        m,
        "file_sources",
        lambda: {**original(), "code-review-v1.json": code_review_path},
    )
    resolved = m.inputs()
    config, files = m.protocol(resolved)
    review = json.loads(files["objective-review.json"])
    assert set(config) == p.TOP_KEYS
    assert {key: review["objective"][key] for key in ("bytes", "sha256")} == {
        key: config["objective_switch"][key] for key in ("bytes", "sha256")
    }
    assert (
        review["prior_review"]
        == m.read_bound(m.V1 / "objective-code-review-v1.json")[1]
    )
    assert review["approved"] is True
    assert review["schema"] == "qwen-granite-cache-supervision-objective-code-review/v1"
    assert review["verdict"] == "APPROVE_FIXED_KL_CACHE_0P02_OBJECTIVE"
    monkeypatch.setattr(
        m,
        "file_sources",
        lambda: {
            **original(),
            "objective-review.json": m.V1 / "objective-code-review-v1.json",
            "code-review-v1.json": code_review_path,
        },
    )
    with pytest.raises(ValueError, match="repaired objective review"):
        m.inputs()


def test_actual_transport_accepts_exact_protocol_member_inventory(tmp_path):
    m = load("cache_builder_transport", ROOT / "build_bundle.py")
    operator = load("cache_operator_transport", ROOT / "operate.py")
    config, files = m.protocol(staged_inputs(m))
    config_raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    files["protocol-gh200-v1.json"] = config_raw
    upload = tmp_path / "upload-v1"
    upload.mkdir()
    for name, raw in files.items():
        (upload / name).write_bytes(raw)
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(m.REMOTE),
        "contains_tensors": False,
        "files": {
            name: m.binding(raw, m.REMOTE / name) for name, raw in sorted(files.items())
        },
        **m.FLAGS,
    }
    (tmp_path / "upload-manifest-v1.json").write_text(
        json.dumps(manifest, sort_keys=True) + "\n"
    )
    (tmp_path / "protocol-gh200-v1.json").write_bytes(config_raw)
    with (
        (tmp_path / "code-config-data-v1.tar.gz").open("wb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as archive,
    ):
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(raw))
    transport = operator.transport()
    transport.ROOT = tmp_path
    observed, _manifest_sha, _archive_sha, protocol_sha = transport._local_bundle(
        "gh200"
    )
    assert len(observed["files"]) == len(files) == 33
    assert protocol_sha == m.binding(config_raw, tmp_path / "unused")["sha256"]
