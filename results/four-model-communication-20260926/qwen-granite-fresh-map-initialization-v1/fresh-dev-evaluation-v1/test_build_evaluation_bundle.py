from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import stat
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
TRAINING = STUDY / "matched-training-v1"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def fixture(subject: Any) -> dict[str, bytes]:
    files = {
        name: (dump({}) if name.endswith(".json") else f"# {name}\n".encode())
        for name in subject.EXTERNAL
    }
    files["historical_evaluation_config.json"] = (
        subject.HISTORICAL_EVALUATION / "protocol-gh200-v1.json"
    ).read_bytes()
    files["data.json"] = (STUDY / "cohort-v1/data-v1/cases-v1.json").read_bytes()
    files["data-acceptance.json"] = (
        STUDY / "cohort-v1/cohort-independent-acceptance-v1.json"
    ).read_bytes()
    files["proposal.md"] = (STUDY / "PROPOSAL.md").read_bytes()
    review = json.loads((STUDY / "proposal-independent-review-v1.json").read_bytes())
    review["proposal"] = subject.binding(files["proposal.md"], Path("proposal.md"))
    files["proposal-review.json"] = dump(review)

    data = json.loads(files["data.json"])
    records: list[dict[str, Any]] = []
    physical_stats: list[dict[str, Any]] = []
    for index, case_id in enumerate(data["validation_ids"]):
        identity = {
            "path": f"/accepted/source-{index:02d}.pt",
            "bytes": 1000 + index,
            "device": 7,
            "inode": 100 + index,
            "mtime_ns": 1000 + index,
        }
        records.append({"case_id": case_id, "stat_identity": identity})
        physical_stats.append({**identity, "mode": stat.S_IFREG | 0o444})
    source_manifest = {
        "schema": "qwen-granite-fresh-map-initialization-source-combined-manifest/v1",
        "total_cases": 64,
        "source_only": True,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 64,
        "records": records,
        **subject.FLAGS,
    }
    files["source-manifest.json"] = dump(source_manifest)
    capture_result = {
        "schema": "qwen-granite-fresh-map-initialization-source-capture-result/v1",
        "total_cases": 64,
        "dev_cases": 64,
        "new_cases": 64,
        "reused_cases": 0,
        "source_only": True,
        "recipient_forward_performed": False,
        "target_model_loaded": False,
        "dev_continuation_or_target_forward_performed": False,
        "combined_manifest": subject.binding(
            files["source-manifest.json"], Path("source-manifest.json")
        ),
        **subject.FLAGS,
    }
    files["capture-result.json"] = dump(capture_result)
    files["capture-physical-closure.json"] = dump(
        {
            "schema": "qwen-granite-fresh-map-initialization-source-capture-physical-closure/v1",
            "verdict": "PASS_FRESH_MAP_INITIALIZATION_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
            "new_tensor_files_rehashed": 64,
            "historical_files_rehashed": 0,
            "new_tensor_stat_identities": physical_stats,
            **subject.FLAGS,
        }
    )
    files["capture-acceptance.json"] = dump(
        {
            "schema": "qwen-granite-fresh-map-initialization-fresh-dev-source-capture-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_FRESH_DEV_SOURCE_CAPTURE",
            "approved": True,
            "result": subject.binding(
                files["capture-result.json"], Path("result.json")
            ),
            "physical_closure": subject.binding(
                files["capture-physical-closure.json"], Path("physical.json")
            ),
            **subject.FLAGS,
        }
    )

    training_result = json.loads((TRAINING / "training-result-v1.json").read_bytes())
    training_physical = json.loads(
        (TRAINING / "training-physical-closure-v1.json").read_bytes()
    )
    target = dump({"schema": "accepted-target-model-manifest/v1"})
    files["accepted-target-model-manifest.json"] = target
    target_manifest = json.loads(target)
    metadata_names = (
        "fresh-normalized-depth-metadata.json",
        "fresh-direct-map-metadata.json",
    )
    for arm, label, name in zip(
        (subject.CONTROL, subject.TREATMENT),
        subject.LABELS,
        metadata_names,
        strict=True,
    ):
        endpoint = training_result["arm_results"][arm]["endpoint"]
        row = {
            "schema": "qwen-granite-fresh-map-initialization-training-endpoint/v1",
            "label": label,
            "arm": arm,
            "step": 960,
            "checkpoint": endpoint["checkpoint"],
            "new_endpoint_hashes": 1,
            "historical_tensor_files_hashed": 0,
            **subject.FLAGS,
        }
        files[name] = dump(row)
        endpoint["metadata"] = subject.binding(files[name], Path(name))
        training_result["arm_results"][arm]["model_before"] = target_manifest
    files["training-result.json"] = dump(training_result)
    files["training-physical-closure.json"] = dump(training_physical)
    acceptance = json.loads(
        (TRAINING / "training-independent-acceptance-v1.json").read_bytes()
    )
    acceptance["result"] = subject.binding(
        files["training-result.json"], Path("result.json")
    )
    acceptance["physical_closure"] = subject.binding(
        files["training-physical-closure.json"], Path("physical.json")
    )
    files["training-acceptance.json"] = dump(acceptance)
    return files


def test_build_config_matches_producer_top_and_payload_inventory() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "fresh_eval_builder")
    producer = load(HERE / "evaluate_phase.py", "fresh_eval_producer")
    assert subject.file_sources()["comparator.py"] == HERE / "compare_fresh_map.py"
    config, payloads = subject.build_config(fixture(subject))
    assert set(config) == producer.TOP_KEYS
    assert set(config["helpers"]) == producer.HELPERS
    assert config["tensor_budget"] == {
        "native_reference_cpu_bytes_maximum": 1 << 30,
        "disk_reserve_bytes": 30 << 30,
    }
    assert config["timeout_seconds"] == 600
    assert config["inner_timeout_seconds"] == 480
    assert len(payloads) == 21
    built = subject.build_payload(fixture(subject))
    assert len(built["files"]) == 22
    assert built["manifest"]["contains_tensors"] is False
    assert (
        built["manifest"]["files"]["protocol-gh200-v1.json"]["sha256"]
        == (built["manifest"]["config"]["sha256"])
    )


def test_actual_accepted_inputs_build_exact_payload() -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "fresh_eval_builder_actual")
    files = subject.snapshot_sources()
    built = subject.build_payload(files)
    assert len(files) == 20
    assert len(built["files"]) == 22
    assert built["config"]["schema"] == (
        "qwen-granite-fresh-map-initialization-fresh-dev-evaluation-config/v1"
    )
    assert (
        built["config"]["training_acceptance"]["sha256"]
        == subject.binding(files["training-acceptance.json"], Path("unused"))["sha256"]
    )


def test_actual_payload_passes_producer_metadata_and_stat_only_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "fresh_eval_builder_preflight")
    producer = load(HERE / "evaluate_phase.py", "fresh_eval_producer_preflight")
    files = subject.snapshot_sources()
    config, payloads = subject.build_config(files)
    for name, raw in payloads.items():
        producer._RAW_SNAPSHOTS[subject.REMOTE_CODE / name] = raw
    historical = json.loads(files["historical_evaluation_config.json"])
    generalization = subject.CAMPAIGN / "qwen-granite-generalization-v1/upload-v1"
    for name, record in historical["helpers"].items():
        raw = (generalization / f"{name}.py").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == record["sha256"]
        producer._RAW_SNAPSHOTS[Path(record["path"])] = raw
    roster = (
        subject.CAMPAIGN
        / "qwen-granite-adapter-fit-map-retry-v1/upload-v1/roster-manifest-v1.json"
    ).read_bytes()
    assert hashlib.sha256(roster).hexdigest() == historical["manifest"]["sha256"]
    producer._RAW_SNAPSHOTS[Path(historical["manifest"]["path"])] = roster
    physical = json.loads(files["training-physical-closure.json"])
    identities = {row["path"]: row for row in physical["endpoint_stat_identities"]}

    def stat_check(record: Any) -> Path:
        identity = identities[record["path"]]
        assert record["bytes"] == identity["bytes"]
        return Path(record["path"])

    monkeypatch.setattr(producer, "stat_check", stat_check)
    monkeypatch.setattr(producer, "stat_identity", lambda path: identities[str(path)])
    monkeypatch.setattr(producer, "__file__", config["code"]["driver"]["path"])
    raw = (json.dumps(config, indent=2, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    validated = producer.validate_config(
        config, Path("/virtual/protocol.json"), digest, observed_sha=digest
    )
    assert len(validated["dev"]) == len(validated["source_by_id"]) == 64
    assert len(validated["checkpoint_stats"]) == 2


@pytest.mark.parametrize("mutation", ("capture_stat", "target_model", "proposal"))
def test_build_config_rejects_rebound_inputs(mutation: str) -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "fresh_eval_builder_hostile")
    files = fixture(subject)
    if mutation == "capture_stat":
        physical = json.loads(files["capture-physical-closure.json"])
        physical["new_tensor_stat_identities"][0]["bytes"] = 999
        files["capture-physical-closure.json"] = dump(physical)
        accepted = json.loads(files["capture-acceptance.json"])
        accepted["physical_closure"] = subject.binding(
            files["capture-physical-closure.json"], Path("physical.json")
        )
        files["capture-acceptance.json"] = dump(accepted)
        message = "source capture stat identities changed"
    elif mutation == "target_model":
        result = json.loads(files["training-result.json"])
        result["arm_results"][subject.CONTROL]["model_before"] = {}
        files["training-result.json"] = dump(result)
        accepted = json.loads(files["training-acceptance.json"])
        accepted["result"] = subject.binding(
            files["training-result.json"], Path("result.json")
        )
        files["training-acceptance.json"] = dump(accepted)
        message = "accepted endpoint metadata changed"
    else:
        review = json.loads(files["proposal-review.json"])
        review["gpu_launched"] = True
        files["proposal-review.json"] = dump(review)
        message = "proposal review changed"
    with pytest.raises(subject.EvaluationBundleError, match=message):
        subject.build_config(files)


def test_snapshot_sources_fails_before_any_partial_payload_when_capture_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    subject = load(HERE / "build_evaluation_bundle.py", "fresh_eval_builder_missing")
    sources = {name: tmp_path / name for name in subject.EXTERNAL}
    for name, path in sources.items():
        if name != "capture-acceptance.json":
            path.write_bytes(b"{}\n")
    monkeypatch.setattr(subject, "file_sources", lambda: sources)
    with pytest.raises(subject.EvaluationBundleError, match="capture-acceptance.json"):
        subject.snapshot_sources()
