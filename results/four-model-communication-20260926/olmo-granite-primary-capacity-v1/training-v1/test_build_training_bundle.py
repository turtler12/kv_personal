from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def staged_inputs(builder):
    sources = builder.file_sources()
    return {
        "predecessor": json.loads(
            (builder.FEASIBILITY / "protocol-h100-v1.json").read_bytes()
        ),
        "payloads": {
            name: b"{}\n" if name == "code-review-v1.json" else path.read_bytes()
            for name, path in sources.items()
        },
    }


def test_metadata_only_snapshot_rejects_tensor_and_symlink(tmp_path: Path) -> None:
    builder = load(
        "primary_training_builder_snapshot", ROOT / "build_training_bundle.py"
    )
    tensor = tmp_path / "old.pt"
    tensor.write_bytes(b"x")
    with pytest.raises(ValueError, match="metadata/code"):
        builder.read_bound(tensor)
    target = tmp_path / "target.json"
    target.write_text("{}\n")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(OSError):
        builder.read_bound(link)


def test_protocol_matches_actual_producer_and_accepted_h2_lineage() -> None:
    builder = load(
        "primary_training_builder_contract", ROOT / "build_training_bundle.py"
    )
    producer = load("primary_training_producer_contract", ROOT / "training_phase.py")
    config, files = builder.protocol(staged_inputs(builder))
    predecessor = json.loads(
        (builder.FEASIBILITY / "protocol-h100-v1.json").read_bytes()
    )
    assert set(config) == producer.TOP_KEYS
    assert set(config["helpers"]) == producer.HELPERS
    assert config["cuda"] == predecessor["cuda"]
    assert config["lock"] == predecessor["lock"]
    assert config["models"] == predecessor["models"]
    assert config["dimensions"] == producer.DIMENSIONS
    assert config["training"] == {
        "arms": list(producer.ARMS),
        "updates_per_arm": 2048,
        "total_updates": 4096,
        "epochs_per_arm": 1,
        "cases": 2048,
        "objective": "pure_kl",
        "scored_tokens": 64,
        "schedule_sha256": producer.SCHEDULE_SHA256,
        "fresh_optimizer_each_arm": True,
    }
    assert config["tensor_budget"] == {
        "historical_tensor_files": 2050,
        "new_tensor_files": 2,
        "control_endpoint_serialized_bytes_maximum": 819_085_632,
        "treatment_endpoint_serialized_bytes_maximum": 1_007_829_312,
        "pair_endpoint_serialized_bytes_maximum": 1_826_914_944,
        "metadata_bytes_maximum": 512 << 20,
        "disk_reserve_bytes": 30 << 30,
        "minimum_free_bytes": 34_039_169_664,
    }
    assert config["timeout_seconds"] == 9000
    assert config["inner_timeout_seconds"] == 8760
    assert all(not name.endswith(".pt") for name in files)
    assert set(config["serialization_sources"]) == set(
        producer.SERIALIZATION_SOURCE_SHA256
    )


def test_actual_inputs_replay_with_transient_exact_code_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("primary_training_builder_inputs", ROOT / "build_training_bundle.py")
    original = builder.file_sources()
    review_path = tmp_path / "code-review-v1.json"
    review = {
        "schema": "olmo-granite-primary-capacity-paired-training-code-review/v1",
        "verdict": "APPROVE_FIXED_PRIMARY_CAPACITY_PAIRED_TRAINING_CODE",
        "approved": True,
        "files": {
            name: builder.binding((ROOT / name).read_bytes(), ROOT / name)
            for name in builder.REVIEWED
        },
        "feasibility_acceptance": builder.read_bound(
            original["feasibility-acceptance.json"]
        )[1],
        "feasibility_result": builder.read_bound(original["feasibility-result.json"])[
            1
        ],
        "feasibility_physical_closure": builder.read_bound(
            original["feasibility-physical-closure.json"]
        )[1],
        **builder.FLAGS,
    }
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    monkeypatch.setattr(
        builder,
        "file_sources",
        lambda: {**original, "code-review-v1.json": review_path},
    )
    resolved = builder.inputs()
    config, files = builder.protocol(resolved)
    assert (
        config["feasibility_acceptance"]["sha256"]
        == builder.PINS["feasibility-acceptance.json"]
    )
    assert len(files) == 10
    assert len(config["helpers"]) == 14


def test_builder_config_reaches_actual_producer_metadata_validator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load(
        "primary_training_builder_producer", ROOT / "build_training_bundle.py"
    )
    config, files = builder.protocol(staged_inputs(builder))
    stage = tmp_path / "code-v1"
    stage.mkdir()
    for name, raw in files.items():
        (stage / name).write_bytes(raw)
    producer = load("primary_training_producer_validation", stage / "training_phase.py")

    def local_binding(path: Path) -> dict[str, object]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    for record in [
        config["predecessor_config"],
        config["feasibility_acceptance"],
        config["feasibility_result"],
        config["feasibility_physical_closure"],
        *config["code"].values(),
    ]:
        local = stage / Path(str(record["path"])).name
        record.update(local_binding(local))

    selected = json.loads(
        (
            builder.STUDY.parent
            / "olmo-granite-two-source-gate-v1/feasibility-allocator42-v1/upload-v1/predecessor-config.json"
        ).read_bytes()
    )
    data = builder.STUDY.parent / "olmo-granite-route-v1/data-v1/cases-v1.json"
    manifest = (
        builder.STUDY.parent
        / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json"
    )
    assert producer.same_content_binding(local_binding(data), selected["data"])
    assert producer.same_content_binding(
        local_binding(manifest), selected["source_manifest"]
    )
    selected["data"] = local_binding(data)
    selected["source_manifest"] = local_binding(manifest)
    capture_physical = (
        builder.STUDY.parent / "olmo-granite-route-v1/capture-physical-closure-v1.json"
    )
    frozen_manifest = (
        builder.STUDY.parent
        / "olmo-granite-selected-layer-comparison-v1/evaluation-v1/upload-v1/manifest.json"
    )
    assert producer.same_content_binding(
        local_binding(capture_physical), selected["capture_physical_closure"]
    )
    assert producer.same_content_binding(
        local_binding(frozen_manifest), selected["manifest"]
    )
    selected["capture_physical_closure"] = local_binding(capture_physical)
    selected["manifest"] = local_binding(frozen_manifest)

    accepted_prefix = str(
        builder.FEASIBILITY_REMOTE
        if hasattr(builder, "FEASIBILITY_REMOTE")
        else "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/feasibility-source-contract-v2/code-v1"
    )
    original_read = producer.read_bound

    def remapped_read(record):
        path = Path(str(record["path"]))
        if str(path).startswith(accepted_prefix + "/"):
            local = builder.UPSTREAM / path.name
            return original_read({**record, "path": str(local)})
        if str(path).startswith("/usr/lib/python3/dist-packages/torch/"):
            return path, b""
        return original_read(record)

    fake_predecessor = SimpleNamespace(
        validate_config=lambda *_args: {
            "predecessor": selected,
            "initialized_manifest": {},
            "initialized_stat": {},
            "seeded_stat": {},
            "modules": {
                "predecessor_phase": SimpleNamespace(
                    validate_source_physical_records=lambda *_args: None
                )
            },
        }
    )
    monkeypatch.setattr(producer, "read_bound", remapped_read)
    monkeypatch.setattr(
        producer,
        "load_module_bytes",
        lambda name, _path, _raw: fake_predecessor
        if name == "accepted_primary_capacity_feasibility"
        else pytest.fail("unexpected module import"),
    )
    raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_path = stage / "protocol-h100-v1.json"
    config_path.write_bytes(raw)
    validated = producer.validate_config(
        config, config_path, hashlib.sha256(raw).hexdigest(), raw
    )
    assert len(validated["schedule"]) == 2048
    assert len(validated["source_records"]) == 2048


def test_build_stops_before_any_input_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load(
        "primary_training_builder_nooverwrite", ROOT / "build_training_bundle.py"
    )
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    (tmp_path / "protocol-h100-v1.json").write_bytes(b"old")
    monkeypatch.setattr(builder, "inputs", lambda: pytest.fail("must not read inputs"))
    with pytest.raises(FileExistsError):
        builder.build()


def test_write_exclusive_handles_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load("primary_training_builder_write", ROOT / "build_training_bundle.py")
    original = builder.os.write

    def partial(descriptor: int, value: memoryview) -> int:
        return original(descriptor, value[: max(1, len(value) // 3)])

    monkeypatch.setattr(builder.os, "write", partial)
    destination = tmp_path / "receipt.json"
    expected = b"x" * 100_003
    builder.write_exclusive(destination, expected)
    assert destination.read_bytes() == expected


def test_actual_member_count_round_trips_frozen_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = load(
        "primary_training_builder_transport", ROOT / "build_training_bundle.py"
    )
    operator = load("primary_training_operator_transport", ROOT / "operate_training.py")
    resolved = staged_inputs(builder)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "inputs", lambda: resolved)
    receipt = builder.build()
    assert receipt["files"] == 11
    transport = operator.transport()
    transport.ROOT = tmp_path
    manifest, _manifest_sha, _archive_sha, _config_sha = transport._local_bundle("h100")
    assert len(manifest["files"]) == 11
    assert set(manifest["files"]) == {
        path.name for path in (tmp_path / "upload-v1").iterdir()
    }
