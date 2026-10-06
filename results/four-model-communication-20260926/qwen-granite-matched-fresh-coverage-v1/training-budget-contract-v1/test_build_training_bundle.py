from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


subject = load("matched_fresh_builder_test", HERE / "build_training_bundle.py")


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(subject.encoded(value))
    return subject.read_bound(path)[1]


def fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    study = tmp_path / "qwen-granite-matched-fresh-coverage-v1"
    root = study / "training-budget-contract-v1"
    original = study / "training-v1"
    capture = study / "capture-v1"
    root.mkdir(parents=True)
    original.mkdir()
    (root / "RETRY-AMENDMENT.md").write_bytes((HERE / "RETRY-AMENDMENT.md").read_bytes())
    (original / "training-cpu-preflight-failure-v1.json").write_bytes(
        (HERE.parent / "training-v1/training-cpu-preflight-failure-v1.json").read_bytes()
    )
    for name in subject.REVIEWED_FILES:
        # Collector code is under independent development; this fixture freezes
        # its own reviewed stand-in without importing or executing it.
        (root / name).write_bytes(
            (HERE / name).read_bytes()
            if (HERE / name).is_file()
            else b"# reviewed fixture\n"
        )
    for name in (
        "PLAN.md",
        "prospective-inputs-v1.json",
        "prospective-plan-review-v1.json",
        "data-v1/cases-v1.json",
        "data-v1/data-independent-acceptance-v1.json",
    ):
        p = study / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((HERE.parent / name).read_bytes())
    data = json.loads((study / "data-v1/cases-v1.json").read_bytes())
    data_bound = subject.read_bound(study / "data-v1/cases-v1.json")[1]
    ids = data["validation_ids"] + data["operative_training_ids"]
    by_id = {r["id"]: r for r in data["validation_cases"] + data["training_cases"]}
    records = [
        {
            "case_id": i,
            "study_split": by_id[i]["study_split"],
            "provenance": "matched_fresh_new_source_capture",
            "file": {
                "path": f"/synthetic/unread/source/{index:04d}.pt",
                "bytes": index + 1,
                "sha256": f"{index + 1:064x}",
            },
        }
        for index, i in enumerate(ids)
    ]
    full = {
        "schema": "qwen-granite-matched-fresh-coverage-source-combined-manifest/v1",
        "total_cases": 1024,
        "training_cases": 960,
        "dev_cases": 64,
        "records": records,
        **subject.FLAGS,
    }
    run = capture / "retrieved-capture-v1/run-v1"
    full_bound = dump(run / "source/combined-manifest.json", full)
    result = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-result/v1",
        "config_sha256": "a" * 64,
        "training_cases": 960,
        "dev_cases": 64,
        "data": data_bound,
        "combined_manifest": full_bound,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **subject.FLAGS,
    }
    result_bound = dump(run / "result.json", result)
    physical = {
        "schema": "qwen-granite-matched-fresh-coverage-source-capture-physical-closure/v1",
        "verdict": "PASS_MATCHED_FRESH_COVERAGE_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "config": {"path": "/synthetic/protocol.json", "bytes": 1, "sha256": "a" * 64},
        "result": result_bound,
        "new_tensor_files_rehashed": 1024,
        "historical_tensor_files_rehashed": 0,
        "historical_tensor_files_transported": 0,
        "strict_zero_cleanup": True,
        "prehash_metadata_validated": True,
        "new_tensor_bindings": [r["file"] for r in records],
        **subject.FLAGS,
    }
    physical_bound = dump(capture / "capture-physical-closure-v1.json", physical)
    dump(
        capture / "capture-independent-acceptance-v1.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-source-capture-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_MATCHED_FRESH_SOURCE_CAPTURE_PHASE",
            "approved": True,
            "config_sha256": "a" * 64,
            "data": data_bound,
            "source_manifest": full_bound,
            "physical_closure": physical_bound,
            "result": result_bound,
            **subject.FLAGS,
        },
    )
    operative_binding = dump(
        original / "training-source-manifest-v1.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-training-source-manifest/v1",
            "source_manifest": full_bound,
            "records": records[64:],
            "case_ids": data["operative_training_ids"],
            "cases": 960,
            "dev_case_ids_excluded": data["validation_ids"],
            "dev_paths_excluded": [r["file"]["path"] for r in records[:64]],
            "source_only": True,
            **subject.FLAGS,
        },
    )
    dump(
        root / "training-code-review-v1.json",
        {
            "schema": "qwen-granite-matched-fresh-coverage-training-code-review/v1",
            "verdict": "APPROVE_MATCHED_FRESH_COVERAGE_TRAINING_IMPLEMENTATION",
            "approved": True,
            "files": {
                n: subject.read_bound(root / n)[1] for n in subject.REVIEWED_FILES
            },
            "retry_amendment": subject.read_bound(root / "RETRY-AMENDMENT.md")[1],
            "cpu_preflight_failure": subject.read_bound(
                original / "training-cpu-preflight-failure-v1.json"
            )[1],
            **subject.FLAGS,
        },
    )
    monkeypatch.setattr(subject, "ROOT", root)
    monkeypatch.setattr(subject, "STUDY", study)
    monkeypatch.setattr(subject, "ORIGINAL_TRAINING", original)
    monkeypatch.setattr(
        subject, "OPERATIVE_SOURCE_MANIFEST_SHA256", operative_binding["sha256"]
    )
    monkeypatch.setattr(subject, "CAPTURE", capture)
    return root


def test_actual_prior_lineage_new_capture_contract_and_one_snapshot_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = fixture(monkeypatch, tmp_path)
    original = subject.read_bound
    counts = {}

    def metadata_only(p: Path) -> Any:
        assert p.suffix not in (".pt", ".bin", ".safetensors")
        counts[p] = counts.get(p, 0) + 1
        return original(p)

    monkeypatch.setattr(subject, "read_bound", metadata_only)
    resolved = subject.inputs()
    assert set(counts.values()) == {1}
    config = subject.protocol(resolved)
    producer = load("matched_fresh_builder_actual_producer", HERE / "training_phase.py")
    assert set(config) == producer.TOP_KEYS
    assert config["training"]["endpoint_label"] == "fresh_coverage_endpoint_02496"
    assert config["starting_checkpoint"]["sha256"] == subject.START_SHA256
    assert config["tensor_budget"] == {
        "endpoint_bytes_maximum": 1 << 30,
        "endpoint_serialized_bytes_maximum": 308207968,
        "source_serialized_bytes_maximum": 140397055533,
        "study_serialized_bytes_maximum": 172609310253,
        "minimum_free_bytes": 172609310253,
        "disk_reserve_bytes": 30 << 30,
    }
    stage = tmp_path / "producer-validation-stage"
    stage.mkdir()
    staged_payload = dict(resolved["payload"])
    staged_payload["starting-adapter-manifest.json"] = subject.encoded(
        resolved["values"]["starting_checkpoint_metadata"]["adapter_manifest"]
    )
    staged_payload["seeded-control-manifest.json"] = subject.encoded(
        resolved["values"]["seeded_control_metadata"]["adapter_manifest"]
    )
    for name, raw in staged_payload.items():
        (stage / name).write_bytes(raw)
    helper_root = (
        HERE.parent.parent
        / "qwen-granite-adapter-fit-map-retry-v1/upload-v1"
    )

    def resolve_binding(value: dict[str, Any]) -> Path:
        name = Path(value["path"]).name
        if name == "training_phase.py":
            candidate = HERE / name
        elif (stage / name).is_file():
            candidate = stage / name
        elif (helper_root / name).is_file():
            candidate = helper_root / name
        else:
            candidate = helper_root.parent / name
        assert candidate.is_file()
        assert candidate.stat().st_size == value["bytes"]
        assert producer.sha256(candidate) == value["sha256"]
        return candidate

    historical = tmp_path / "historical"
    historical.mkdir()

    def resolve_stat_binding(value: dict[str, Any]) -> Path:
        candidate = historical / Path(value["path"]).name
        with candidate.open("wb") as stream:
            stream.truncate(value["bytes"])
        return candidate

    monkeypatch.setattr(producer, "check", resolve_binding)
    monkeypatch.setattr(producer, "stat_check", resolve_stat_binding)
    config_path = tmp_path / "actual-built-protocol.json"
    config_path.write_bytes(subject.encoded(config))
    validated = producer.validate_config(
        config, config_path, producer.sha256(config_path)
    )
    assert len(validated["schedule"]) == 960
    assert len(validated["source_manifest"]["records"]) == 960
    monkeypatch.setattr(subject, "inputs", lambda: resolved)
    (root / "training_phase.py").write_text("# changed after snapshot\n")
    receipt = subject.build()
    assert receipt["files"] == 23
    assert (root / "upload-v1/training_phase.py").read_bytes() == resolved["payload"][
        "training_phase.py"
    ]
    operator = load(
        "matched_fresh_builder_actual_operator", HERE / "operate_training.py"
    )
    transport = operator.transport()
    transport.ROOT = root
    manifest, _, _, sha = transport._local_bundle("gh200")
    assert (
        sha == receipt["config"]["sha256"]
        and len(manifest["files"]) == receipt["files"]
    )
    with pytest.raises(FileExistsError):
        subject.build()


@pytest.mark.parametrize(
    "name",
    [
        "data-v1/data-independent-acceptance-v1.json",
        "capture-v1/capture-independent-acceptance-v1.json",
    ],
)
def test_missing_acceptance_prevents_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    root = fixture(monkeypatch, tmp_path)
    (root.parent / name).unlink()
    with pytest.raises(ValueError):
        subject.build()
    assert not (root / "upload-v1").exists()


@pytest.mark.parametrize(
    "mutation",
    ["code", "plan", "acceptance", "physical", "dev_leak", "order", "retry", "failure"],
)
def test_mutated_inputs_stop_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mutation: str
) -> None:
    root = fixture(monkeypatch, tmp_path)
    if mutation == "code":
        (root / "training_phase.py").write_text("# changed\n")
    elif mutation == "plan":
        (root.parent / "PLAN.md").write_text("changed\n")
    elif mutation == "retry":
        (root / "RETRY-AMENDMENT.md").write_text("changed\n")
    elif mutation == "failure":
        (root.parent / "training-v1/training-cpu-preflight-failure-v1.json").write_text(
            "{}\n"
        )
    else:
        if mutation == "acceptance":
            p = root.parent / "capture-v1/capture-independent-acceptance-v1.json"
        elif mutation == "physical":
            p = root.parent / "capture-v1/capture-physical-closure-v1.json"
        else:
            p = root.parent / "training-v1/training-source-manifest-v1.json"
        value = json.loads(p.read_bytes())
        if mutation == "acceptance":
            value["approved"] = False
        elif mutation == "physical":
            value["historical_tensor_files_rehashed"] = 1
        elif mutation == "dev_leak":
            value["records"][0]["file"]["path"] = value["dev_paths_excluded"][0]
        else:
            value["records"].reverse()
        dump(p, value)
    with pytest.raises(ValueError):
        subject.build()
    assert not (root / "upload-v1").exists()
