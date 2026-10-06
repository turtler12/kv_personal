"""Replay accepted local metadata; synthesize only the two unfinished phases."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
RESULTS = STUDY.parent
SPEC = importlib.util.spec_from_file_location("actual_selected_prerequisites", HERE / "eval_phase.py")
assert SPEC and SPEC.loader
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


@pytest.fixture
def actual_metadata(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], dict[str, Any]]:
    config: dict[str, Any] = {}
    values: dict[str, Any] = {}

    def put(name: str, value: dict[str, Any], raw: bytes | None = None) -> dict[str, Any]:
        raw = raw if raw is not None else json.dumps(value, sort_keys=True).encode()
        values[name] = value
        record = {"path": f"/fixture/{name}.json", "bytes": len(raw),
                  "sha256": hashlib.sha256(raw).hexdigest()}
        config[name] = record
        return record

    def actual(name: str, path: Path) -> None:
        raw = path.read_bytes()
        put(name, json.loads(raw), raw)

    phases = {
        "baseline_training": (RESULTS / "olmo-granite-route-v1/training-admission-retry-v1", "training"),
        "baseline_evaluation": (RESULTS / "olmo-granite-route-v1/evaluation-manifest-device-retry-v1", "evaluation"),
        "initialization": (STUDY / "initialization-trace-retry-v1", "initialization"),
        "calibration": (STUDY / "calibration-v1", "calibration"),
    }
    for prefix, (directory, phase) in phases.items():
        actual(prefix + "_acceptance", directory / f"{phase}-independent-acceptance-v1.json")
        actual(prefix + "_physical_closure", directory / f"{phase}-physical-closure-v1.json")
        actual(prefix + "_result", directory / f"retrieved-{phase}-v1/run-v1/result.json")
    actual("baseline_evaluation_config", phases["baseline_evaluation"][0] / "protocol-h100-v1.json")
    actual("fresh_dev_cases", STUDY / "fresh-dev-candidate-repair-v1.json")
    actual("fresh_dev_acceptance", STUDY / "fresh-dev-independent-acceptance-v1.json")
    fit = RESULTS / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1"
    init = phases["initialization"][0] / "retrieved-initialization-v1/run-v1/initialization"
    actual("normalized_depth_metadata", phases["baseline_training"][0] / "retrieved-training-v1/run-v1/training/adapter-endpoint-02048.json")
    actual("normalized_depth_seeded_metadata", fit / "training/adapter-seeded-untrained.json")
    actual("normalized_depth_seeded_control_proof", fit / "initialization/seeded-control-proof.json")
    actual("primary_monotone_seeded_metadata", init / "adapter-seeded-untrained.json")
    actual("primary_monotone_seeded_control_proof", init / "seeded-control-proof.json")
    actual("accepted_target_model_manifest", phases["baseline_training"][0] / "retrieved-training-v1/run-v1/model-before.json")
    config["primary_mapping"] = values["calibration_result"]["mapping"]["source_by_target"]
    for key in ("normalized_depth", "normalized_depth_seeded", "primary_monotone_seeded"):
        config[key + "_checkpoint"] = values[key + "_metadata"]["checkpoint"]

    # The selected training and H64 capture have not completed. Their fixture
    # fields follow the current producer/collector contract, not saved evidence.
    config["primary_monotone_checkpoint"] = {
        "path": "/fixture/selected-endpoint.pt", "bytes": 785536313, "sha256": "a" * 64,
    }
    selected = dict(values["normalized_depth_metadata"],
                    schema="olmo-granite-selected-layer-training-checkpoint/v1",
                    label="endpoint-primary-monotone-02048", mapping="primary_monotone",
                    checkpoint=config["primary_monotone_checkpoint"])
    put("primary_monotone_metadata", selected)
    endpoint_stat = {key: config["primary_monotone_checkpoint"][key] for key in ("path", "bytes")}
    endpoint_stat.update(device=64769, inode=9999, mtime_ns=1791028000000000000)

    def future(prefix: str, schema: str, verdict: str,
               result: dict[str, Any], physical: dict[str, Any]) -> None:
        result = {"schema": schema + "-result/v1", "config_sha256": "f" * 64,
                  **result, **subject.FLAGS}
        result_ref = put(prefix + "_result", result)
        physical_ref = put(prefix + "_physical_closure", {
            "schema": schema + "-physical-closure/v1", "config": {"sha256": "f" * 64},
            "result": result_ref, "strict_zero_cleanup": True, "contains_tensors": False,
            **physical, **subject.FLAGS,
        })
        put(prefix + "_acceptance", {
            "schema": schema + "-independent-acceptance/v1", "verdict": verdict,
            "approved": True, "config_sha256": "f" * 64,
            "result": result_ref, "physical_closure": physical_ref, **subject.FLAGS,
        })

    future("training", "olmo-granite-selected-layer-training",
           "ACCEPT_VALID_SELECTED_LAYER_TRAINING_PHASE", {
               "updates": 2048, "fresh_optimizer": True, "training_performed": True,
               "evaluation_performed": False, "endpoint": config["primary_monotone_metadata"],
               "model_before": config["accepted_target_model_manifest"],
           }, {
               "new_endpoint_files_rehashed": 1, "source_files_statted": 2048,
               "historical_source_files_rehashed": 0,
               "endpoint": config["primary_monotone_checkpoint"], "endpoint_stat": endpoint_stat,
           })
    data = values["fresh_dev_cases"]
    rows = [{"case_id": row["id"], "study_split": "candidate_validation",
             "file": {"path": f"/fixture/source-{i}.pt", "bytes": 100, "sha256": "b" * 64}}
            for i, row in enumerate(data["cases"])]
    put("source_manifest", {"schema": "olmo-granite-selected-layer-source-combined-manifest/v1", "records": rows})
    future("capture", "olmo-granite-selected-layer-source-capture",
           "ACCEPT_VALID_SELECTED_LAYER_SOURCE_CAPTURE", {
               "total_cases": 64, "source_only": True, "recipient_forward_performed": False,
               "combined_manifest": config["source_manifest"],
           }, {
               "new_tensor_bindings": [row["file"] for row in rows],
               "new_tensor_files_rehashed": 64, "historical_files_rehashed": 0,
           })
    anchor = subject.derive_checkpoint_anchor(
        config, values["baseline_evaluation_physical_closure"],
        values["training_physical_closure"], values["initialization_physical_closure"],
    )
    put("checkpoint_stat_identities", anchor)
    stat_rows = {row["path"]: row for row in anchor["files"]}
    monkeypatch.setattr(subject, "read_bound", lambda _config, key: values[key])
    monkeypatch.setattr(subject, "stat_check", lambda record: Path(record["path"]))
    monkeypatch.setattr(subject, "stat_identity", lambda path: stat_rows[str(path)])
    return config, values


def test_actual_accepted_metadata_and_future_phase_contracts_interoperate(actual_metadata: tuple) -> None:
    config, values = actual_metadata
    assert values["fresh_dev_cases"]["final_dev_frozen"] is False
    assert values["fresh_dev_acceptance"]["final_dev_frozen"] is True
    result = subject.validate_prerequisites(config)
    assert len(result["dev"]) == 64
    assert len(result["checkpoint_stats"]) == 4


@pytest.mark.parametrize("change", ["candidate_freeze", "missing_hash_count", "replaced_inode", "wrong_path", "seed_hash", "physical_binding", "baseline_config"])
def test_metadata_drift_is_rejected(actual_metadata: tuple, change: str) -> None:
    config, values = actual_metadata
    if change == "candidate_freeze":
        values["fresh_dev_cases"]["final_dev_frozen"] = True
    elif change == "missing_hash_count":
        del values["training_physical_closure"]["historical_source_files_rehashed"]
    elif change == "replaced_inode":
        anchor = copy.deepcopy(values["checkpoint_stat_identities"])
        anchor["files"][0]["inode"] += 1
        values["checkpoint_stat_identities"] = anchor
    elif change == "wrong_path":
        values["baseline_evaluation_physical_closure"]["checkpoint_stat_identities"][1]["path"] += ".replacement"
    elif change == "seed_hash":
        values["initialization_physical_closure"]["new_checkpoint_identities"][0]["sha256"] = "0" * 64
    elif change == "physical_binding":
        values["checkpoint_stat_identities"]["physical_closures"]["training"]["sha256"] = "0" * 64
    else:
        config["baseline_evaluation_config"]["sha256"] = "0" * 64
    with pytest.raises(subject.EvaluationPhaseError):
        subject.validate_prerequisites(config)


def test_collector_accepts_actual_frozen_donor_evidence() -> None:
    spec = importlib.util.spec_from_file_location("actual_donor_collector", HERE / "collect_evaluation.py")
    assert spec and spec.loader
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    data = json.loads((STUDY / "fresh-dev-candidate-repair-v1.json").read_bytes())
    cases, donor = collector.validate_dev_contract(data)
    assert len(cases) == len(donor) == 64
