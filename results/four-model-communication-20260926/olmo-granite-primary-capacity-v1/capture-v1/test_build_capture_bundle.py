from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tarfile
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


builder = load("primary_capture_builder", ROOT / "build_capture_bundle.py")
producer = load("primary_capture_producer", ROOT / "capture_phase.py")


def resolved():
    def bind(path: str, size: int = 10):
        return {"path": path, "bytes": size, "sha256": "a" * 64}

    training = {
        "helpers": {name: bind(f"/accepted/{name}.py") for name in builder.HELPERS},
        "cuda": {
            "device": "cuda:0",
            "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
            "protected_pid": 68068,
            "minimum_free_bytes": 50 << 30,
            "allocator_limit_bytes": 42 << 30,
            "process_ceiling_bytes": 43 << 30,
            "minimum_host_available_bytes": 64 << 30,
            "process_rss_ceiling_bytes": 64 << 30,
            "disk_reserve_bytes": 30 << 30,
        },
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 30718008,
        },
        "models": {
            "source": {
                "identity": (
                    "allenai/OLMo-2-1124-7B-Instruct@"
                    "470b1fba1ae01581f270116362ee4aa1b97f4c84"
                ),
                "load_dtype": "float16",
                "execution_dtype": "float32",
            }
        },
    }
    fit = {"manifest": bind("/accepted/roster.json")}
    cases = {
        "source_prefix_tokens_total": 25331,
        "projected_source_capture_raw_bytes": 26561478656,
        "storage_projection": {
            "source_capture_files": 64,
            "source_serialized_bytes_maximum": 29351844250,
        },
    }
    payloads = {
        name: (b"{}\n" if name.endswith(".json") else b"x")
        for name in builder.file_sources()
    }
    return {
        "fit": fit,
        "training_config": training,
        "cases": cases,
        "payloads": payloads,
    }


def test_protocol_matches_exact_producer_contract():
    config, files = builder.protocol(resolved())
    assert set(config) == producer.TOP_KEYS
    assert set(config["helpers"]) == producer.HELPERS
    assert config["cuda"]["allocator_limit_bytes"] == 42 << 30
    assert config["model"] == {
        "alias": "olmo2",
        "identity": (
            "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84"
        ),
        "artifact_manifest_sha256": builder.SOURCE_ARTIFACT,
        "load_dtype": "float16",
        "execution_dtype": "float32",
    }
    assert config["capture"]["total_source_tokens"] == 25331
    assert config["capture"]["total_raw_bytes"] == 26561478656
    assert config["tensor_budget"] == {
        "new_files": 64,
        "new_bytes_maximum": 64 << 30,
        "serialized_bytes_maximum": 29351844250,
        "disk_reserve_bytes": 30 << 30,
    }
    assert config["timeout_seconds"] == 600 and config["inner_timeout_seconds"] == 480
    assert set(files) == set(builder.file_sources()) and not any(
        name.endswith(".pt") for name in files
    )


def test_snapshot_rejects_symlink(tmp_path: Path):
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        builder.read_bound(link)


def test_archive_roundtrip_through_actual_h_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "inputs", resolved)
    result = builder.build()
    operator = load("primary_capture_operator", ROOT / "operate_capture.py")
    base = operator.transport()
    monkeypatch.setattr(base, "ROOT", tmp_path)
    manifest, _, _, config_sha = base._local_bundle("h100")
    assert result["files"] == len(manifest["files"]) == 13
    assert (
        manifest["files"]["collect_capture.py"]["sha256"]
        == hashlib.sha256(
            (tmp_path / "upload-v1/collect_capture.py").read_bytes()
        ).hexdigest()
    )
    assert (
        config_sha == result["config"]["sha256"]
        and manifest["contains_tensors"] is False
    )
    with tarfile.open(tmp_path / "code-config-data-v1.tar.gz", "r:gz") as archive:
        assert set(archive.getnames()) == set(manifest["files"])


def test_generated_protocol_reaches_launcher_prespawn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    launcher = load("primary_capture_launcher", ROOT / "launch_capture.py")
    remote = tmp_path / "capture"
    code = remote / "code-v1"
    code.mkdir(parents=True)
    monkeypatch.setattr(builder, "REMOTE_ROOT", remote)
    monkeypatch.setattr(builder, "REMOTE", code)
    monkeypatch.setattr(launcher, "REMOTE_ROOT", str(remote))
    config, files = builder.protocol(resolved())
    for name, raw in files.items():
        (code / name).write_bytes(raw)
    raw = json.dumps(config, sort_keys=True).encode()
    path = code / "protocol-h100-v1.json"
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    seen = {}

    def boundary(*args, **kwargs):
        kwargs["pre_spawn"]()
        seen["args"] = args[0]
        descriptor = kwargs["pass_fds"][0]
        launcher.os.lseek(descriptor, 0, launcher.os.SEEK_SET)
        seen["driver"] = launcher.os.read(descriptor, 1 << 20)
        return {"returncode": 0}

    monkeypatch.setattr(launcher, "execute", boundary)
    monkeypatch.setattr(launcher, "__file__", str(code / "launch_capture.py"))
    launcher.main(["--config", str(path), "--config-sha256", digest, "--monitor"])
    assert seen["args"][1].startswith("/proc/self/fd/")
    assert seen["driver"] == files["capture_phase.py"]


def test_actual_accepted_metadata_reaches_producer_validation():
    sources = builder.file_sources()
    sources.pop("code-review-v1.json")
    snapshots = {name: builder.read_bound(path) for name, path in sources.items()}
    values = {
        name: json.loads(raw)
        for name, (raw, _) in snapshots.items()
        if name.endswith(".json")
    }
    fit = json.loads(builder.read_bound(builder.FIT_CONFIG)[0])
    actual = {
        "fit": fit,
        "training_config": values["training-config.json"],
        "cases": values["fresh-dev-cases-v1.json"],
        "payloads": {name: raw for name, (raw, _) in snapshots.items()},
    }
    actual["payloads"]["code-review-v1.json"] = b"{}\n"
    config, _ = builder.protocol(actual)

    def local_binding(path: Path) -> dict[str, object]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    for key, name in {
        "fresh_dev_cases": "fresh-dev-cases-v1.json",
        "fresh_dev_acceptance": "fresh-dev-independent-acceptance-v1.json",
        "training_config": "training-config.json",
        "training_acceptance": "training-independent-acceptance-v1.json",
        "training_result": "training-result.json",
        "training_physical_closure": "training-physical-closure-v1.json",
        "proposal": "proposal.md",
        "proposal_review": "proposal-review.json",
    }.items():
        config[key] = local_binding(sources[name])
    config["code"] = {
        "driver": local_binding(ROOT / "capture_phase.py"),
        "launcher": local_binding(ROOT / "launch_capture.py"),
    }
    config["manifest"] = local_binding(
        builder.CAMPAIGN / "native-relative-transfer-v1/roster-manifest-v1.json"
    )

    producer.validate_config(config)
    loaded = producer.load_inputs(config)
    assert len(loaded["ordered_ids"]) == 64
    assert loaded["training_result"]["config_sha256"] == (
        producer.PAIRED_TRAINING_CONFIG_SHA256
    )
    assert loaded["training_physical_closure"]["verdict"] == (
        "PASS_PRIMARY_CAPACITY_PAIRED_TRAINING_PHYSICAL_CLOSURE"
    )
