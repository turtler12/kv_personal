from __future__ import annotations
import hashlib
import importlib.util
import json
import shutil
import tarfile
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent


def load(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


subject = load(HERE / "build_evaluation_bundle.py", "latent_eval_builder")
producer = load(HERE / "evaluate_phase.py", "latent_eval_producer")


def resolved():
    def b(path, n=10):
        return {"path": path, "bytes": n, "sha256": "a" * 64}

    arms = subject.ARMS
    payloads = {
        name: (b"{}\n" if name.endswith(".json") else b"x")
        for name in subject.file_sources()
    }
    values = {name: {} for name in subject.file_sources() if name.endswith(".json")}
    endpoints = [b(f"/remote/{a}.pt", 100 + i) for i, a in enumerate(arms)]
    for a, e in zip(arms, endpoints):
        values[f"{a}-metadata.json"] = {"checkpoint": e}
    model = subject.binding(
        payloads["accepted-target-model-manifest.json"], Path("/accepted/model.json")
    )
    values["training-physical-closure.json"] = {
        "endpoint_stats": {
            a: {
                "path": e["path"],
                "bytes": e["bytes"],
                "device": 1,
                "inode": 2 + i,
                "mtime_ns": 3,
            }
            for i, (a, e) in enumerate(zip(arms, endpoints))
        },
        "seeded_control_checkpoint_stat": {
            "path": "/accepted/seed.pt",
            "bytes": 50,
            "device": 1,
            "inode": 9,
            "mtime_ns": 3,
        },
        "files": {f"run-v1/{a}/model-before.json": model for a in arms},
    }
    base = {
        "helpers": {
            name: b(f"/accepted/{name}.py")
            for name in producer.HELPERS - {"capacity_adapter"}
        },
        "seeded_untrained_checkpoint": b("/accepted/seed.pt", 50),
        "seeded_untrained_metadata": b("/accepted/seed.json"),
        "accepted_target_model_manifest": model,
        "manifest": b("/accepted/roster.json"),
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "external_owner_baseline": [],
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 44 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "models": {
            "source": {
                "alias": "qwen3",
                "identity": producer.SOURCE_IDENTITY,
                "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
                "load_dtype": "float16",
                "execution_dtype": "float32",
            },
            "target": {
                "alias": "granite",
                "identity": producer.TARGET_IDENTITY,
                "artifact_manifest_sha256": producer.TARGET_ARTIFACT,
                "load_dtype": "bfloat16",
                "execution_dtype": "float32",
            },
        },
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
    }
    capacity = {"helpers": {"capacity_adapter": b("/accepted/capacity_adapter.py")}}
    return {
        "payloads": payloads,
        "values": values,
        "base": base,
        "capacity": capacity,
    }, endpoints


def test_protocol_exact_producer_contract(monkeypatch, tmp_path):
    r, endpoints = resolved()
    stats = {
        "files": [
            {"path": "/old/a", "bytes": 1, "device": 1, "inode": 1, "mtime_ns": 1},
            {"path": "/old/b", "bytes": 1, "device": 1, "inode": 2, "mtime_ns": 1},
            {
                "path": "/accepted/seed.pt",
                "bytes": 50,
                "device": 1,
                "inode": 3,
                "mtime_ns": 1,
            },
        ]
    }
    old = tmp_path / "checkpoint-stat-identities.json"
    old.write_text(json.dumps(stats))
    monkeypatch.setattr(subject, "CAMPAIGN", tmp_path)
    p = tmp_path / "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/upload-v1"
    p.mkdir(parents=True)
    (p / "checkpoint-stat-identities.json").write_text(json.dumps(stats))
    config, files = subject.protocol(r)
    assert set(config) == producer.TOP_KEYS
    assert set(config["helpers"]) == producer.HELPERS
    assert list(
        config[k]["path"]
        for k in (
            f"{subject.ARMS[0]}_endpoint_03456_checkpoint",
            f"{subject.ARMS[1]}_endpoint_03456_checkpoint",
        )
    ) == [e["path"] for e in endpoints]
    assert config["timeout_seconds"] == 1800 and config["inner_timeout_seconds"] == 1680
    assert config["tensor_budget"] == {
        "native_reference_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }
    anchors = json.loads(files["checkpoint-stat-identities.json"])
    assert (
        anchors["schema"]
        == "qwen-granite-latent-capacity-evaluation-checkpoint-stat-anchors/v1"
    )
    assert (
        anchors["training_physical_closure_sha256"]
        == subject.hashlib.sha256(files["training-physical-closure.json"]).hexdigest()
    )
    assert anchors["historical_files_hashed"] == 0 and len(anchors["files"]) == 3
    assert len(files) == 23 and not any(name.endswith(".pt") for name in files)
    assert config["seeded_untrained_metadata"]["path"] == str(
        subject.REMOTE / "seeded-untrained-metadata.json"
    )
    assert config["accepted_target_model_manifest"]["path"] == str(
        subject.REMOTE / "accepted-target-model-manifest.json"
    )
    assert config["code"] == {
        k: subject.binding(files[n], subject.REMOTE / n)
        for k, n in subject.CODE.items()
    }


def test_snapshot_rejects_symlink(tmp_path):
    target = tmp_path / "a.json"
    target.write_text("{}")
    link = tmp_path / "b.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        subject.read_bound(link)


def test_build_generic_transport_roundtrip(monkeypatch, tmp_path):
    r, _ = resolved()
    stats = {
        "files": [
            {"path": "/a", "bytes": 1, "device": 1, "inode": 1, "mtime_ns": 1},
            {"path": "/b", "bytes": 1, "device": 1, "inode": 2, "mtime_ns": 1},
            {"path": "/seed", "bytes": 1, "device": 1, "inode": 3, "mtime_ns": 1},
        ]
    }
    p = (
        tmp_path
        / "campaign/qwen-granite-matched-fresh-coverage-v1/evaluation-v1/upload-v1"
    )
    p.mkdir(parents=True)
    (p / "checkpoint-stat-identities.json").write_text(json.dumps(stats))
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    monkeypatch.setattr(subject, "CAMPAIGN", tmp_path / "campaign")
    monkeypatch.setattr(subject, "inputs", lambda: r)
    out = subject.build()
    assert out["files"] == 24
    manifest = json.loads((tmp_path / "upload-manifest-v1.json").read_bytes())
    assert len(manifest["files"]) == 24 and manifest["contains_tensors"] is False
    with tarfile.open(tmp_path / "code-config-data-v1.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == set(manifest["files"])


def test_actual_accepted_metadata_reaches_producer_validator(monkeypatch, tmp_path):
    review_root = tmp_path / "reviewed"
    review_root.mkdir()
    for name in subject.REVIEWED:
        shutil.copy2(HERE / name, review_root / name)
    review = {
        "schema": "qwen-granite-latent-capacity-evaluation-code-review/v1",
        "approved": True,
        "files": {
            name: subject.read_bound(review_root / name)[1] for name in subject.REVIEWED
        },
        **subject.FLAGS,
    }
    (review_root / "evaluation-code-review-v1.json").write_text(json.dumps(review))
    monkeypatch.setattr(subject, "ROOT", review_root)
    config, files = subject.protocol(subject.inputs())
    stage = tmp_path / "code-v1"
    stage.mkdir()
    for name, raw_file in files.items():
        (stage / name).write_bytes(raw_file)
    for key, value in list(config.items()):
        if (
            isinstance(value, dict)
            and set(value) == {"path", "bytes", "sha256"}
            and Path(str(value["path"])).parent == subject.REMOTE
        ):
            name = Path(str(value["path"])).name
            config[key] = subject.binding(files[name], stage / name)
    config["code"] = {
        name: subject.binding(
            files[Path(str(value["path"])).name], stage / Path(str(value["path"])).name
        )
        for name, value in config["code"].items()
    }
    config["code"]["driver"] = subject.binding(
        (HERE / "evaluate_phase.py").read_bytes(), HERE / "evaluate_phase.py"
    )
    raw = json.dumps(config, sort_keys=True).encode()
    path = tmp_path / "protocol.json"
    path.write_bytes(raw)
    original_check = producer.check
    monkeypatch.setattr(
        producer,
        "check",
        lambda value: original_check(value)
        if Path(str(value["path"])).is_file()
        else Path(str(value["path"])),
    )
    anchors = json.loads(files["checkpoint-stat-identities.json"])
    by_path = {row["path"]: row for row in anchors["files"]}
    monkeypatch.setattr(producer, "stat_check", lambda value: Path(str(value["path"])))
    monkeypatch.setattr(producer, "stat_identity", lambda item: by_path[str(item)])
    producer._RAW_SNAPSHOTS.clear()
    validated = producer.validate_config(config, path, hashlib.sha256(raw).hexdigest())
    assert validated["data"]["schema"] == "qwen-granite-latent-capacity-cases/v1"
    assert len(validated["checkpoint_stats"]) == 3
