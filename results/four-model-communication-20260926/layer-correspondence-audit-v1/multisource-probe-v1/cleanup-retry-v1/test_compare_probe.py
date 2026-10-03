from __future__ import annotations

import json
from pathlib import Path

import pytest

import compare_probe as subject
import multi_source_probe as producer


def write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def flags() -> dict[str, bool]:
    return dict(subject.FLAGS)


def evidence(split: str, fit_splits: list[str], case_ids: list[str]) -> dict[str, object]:
    scores = {}
    for mode in ("baseline", "treatment", "shuffled"):
        scores[mode] = {"lambdas": [1.0] * 32}
        for channel in ("k", "v"):
            errors = []
            for layer in range(32):
                error = 0.5
                if layer in subject.TREATED and mode == "treatment":
                    error = 0.45
                elif layer in subject.TREATED and mode == "shuffled":
                    error = 0.49
                errors.append([error] * len(case_ids))
            scores[mode][f"document_{channel}_error"] = errors
            scores[mode][f"document_{channel}_total"] = [
                [1.0] * len(case_ids) for _ in range(32)
            ]
    return producer.evidence(split, fit_splits, case_ids, scores)


def accepted(documents: int) -> dict[str, object]:
    matrix = [[0.5] * 32 for _ in range(36)]
    document = [[[0.5] * 32 for _ in range(36)] for _ in range(documents)]
    return {
        "lambdas": [1.0] * 36,
        "k_r2": matrix,
        "v_r2": matrix,
        "document_k_r2": document,
        "document_v_r2": document,
    }


def fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    staged = tmp_path / "upload-v1"
    ids = {
        "fit": [f"fit-{index:02d}" for index in range(32)],
        "selection": [f"selection-{index:02d}" for index in range(32)],
        "validation": [f"validation-{index:02d}" for index in range(64)],
    }
    rows = [
        {"case_id": case_id, "split": split}
        for split in ("fit", "selection", "validation")
        for case_id in ids[split]
    ]
    samples = staged / "samples.json"
    write(samples, {"schema": "qwen-phi-multisource-samples/v1", "rows": rows})
    audit_result = staged / "audit-result.json"
    mappings = staged / "mappings.json"
    write(audit_result, {
        "edge": "qwen3_to_phi3", "primary": "primary_monotone",
        "outer_probe": accepted(64),
    })
    write(mappings, {
        "mappings": {"primary_monotone": {"source_by_target": list(subject.PRIMARY)}},
        "inner_probe": accepted(32),
        "validation_not_read": True,
    })
    acceptance = staged / "acceptance.json"
    write(acceptance, {
        "schema": "layer-audit-gh200-admission-retry-independent-acceptance/v1",
        "verdict": "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT",
        "edge": "qwen3_to_phi3",
        "primary": "primary_monotone",
        "primary_mapping": list(subject.PRIMARY),
        "bindings": {
            "result": {"bytes": audit_result.stat().st_size, "sha256": subject.sha(audit_result)},
            "frozen_mappings": {"bytes": mappings.stat().st_size, "sha256": subject.sha(mappings)},
        },
        **flags(),
    })
    protocol = {
        "schema": subject.PROTOCOL_SCHEMA,
        "worker_id": "gh200",
        "ridge_fraction": 0.01,
        "bootstrap_samples": 10_000,
        "bootstrap_seed": 2026100203,
        "primary_map": list(subject.PRIMARY),
        "depth_map": list(subject.DEPTH),
        "treated_targets": list(subject.TREATED),
        "untreated_targets": list(subject.UNTREATED),
        "support_gates": subject.GATES,
        "samples": subject.binding(samples),
        "audit_acceptance": subject.binding(acceptance),
        "audit_result": subject.binding(audit_result),
        "frozen_mappings": subject.binding(mappings),
        "postprocessor": subject.binding(Path(subject.__file__).resolve()),
        **flags(),
    }
    protocol_path = tmp_path / "protocol-gh200-v1.json"
    write(protocol_path, protocol)
    protocol_sha = subject.sha(protocol_path)
    run = tmp_path / "run-v1"
    sections = {}
    for split, fit_splits, reference in (
        ("selection", ["fit"], accepted(32)),
        ("validation", ["fit", "selection"], accepted(64)),
    ):
        evidence_path = run / f"{split}-evidence.json"
        write(evidence_path, evidence(split, fit_splits, ids[split]))
        summary = subject._split(
            evidence_path,
            split=split,
            fit_splits=fit_splits,
            expected_ids=ids[split],
            protocol=protocol,
            accepted=reference,
        )
        sections[split] = {
            "case_ids": ids[split],
            "summary": summary,
            "baseline_replay": {
                "all_32_targets": True,
                "tolerance": 1e-10,
                "maximum_absolute_error": 0.0,
            },
            "evidence": subject.binding(evidence_path),
        }
    result = {
        "schema": subject.RESULT_SCHEMA,
        "protocol_sha256": protocol_sha,
        "classification": "MULTISOURCE_PROBE_SUPPORTED",
        "treated_targets": list(subject.TREATED),
        "untreated_targets": list(subject.UNTREATED),
        "fit_case_ids": ids["fit"],
        "selection": sections["selection"],
        "validation": sections["validation"],
        "fit_provenance": {
            "fit_documents": 32,
            "refit_documents": 64,
            "samples_per_document": 8,
            "ridge_fraction": 0.01,
            "source_feature": "aligned_combined_k_then_v",
            "source_width": 2048,
            "target_width": 6144,
        },
        "resource_observations": [
            {
                "stage": stage,
                "process_bytes": 1,
                "allocated_bytes": 1,
                "reserved_bytes": 1,
                "peak_reserved_bytes": 1,
            }
            for stage in ("selection", "validation")
        ],
        "probe_internal_only": True,
        "historically_exposed_train": True,
        **flags(),
    }
    write(run / "result.json", result)
    write(run / "RUN.json", {"pid": 123, "protocol_sha256": protocol_sha, **flags()})
    write(run / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    write(run / "WORK-COMPLETE.json", {
        "pid": 123,
        "protocol_sha256": protocol_sha,
        "result_sha256": subject.sha(run / "result.json"),
        **flags(),
    })
    return run, protocol_path, protocol_sha


def test_real_producer_shape_recomputes_supported_gates(tmp_path: Path) -> None:
    run, protocol, protocol_sha = fixture(tmp_path)
    result = subject.compare(run, protocol, protocol_sha)
    assert result["classification"] == "MULTISOURCE_PROBE_SUPPORTED"
    for split in ("selection", "validation"):
        assert result["splits"][split]["mean_k_delta"] == pytest.approx(0.05)
        assert result["splits"][split]["mean_v_delta_over_shuffled"] == pytest.approx(0.04)
        assert result["splits"][split]["joint_improved_targets"] == 25
        assert result["splits"][split]["paired_document_bootstrap"]["lower"] > 0


def test_untreated_mutation_with_rebound_evidence_fails(tmp_path: Path) -> None:
    run, protocol, protocol_sha = fixture(tmp_path)
    path = run / "validation-evidence.json"
    value = subject._json(path)
    value["rows"][0]["layers"][subject.UNTREATED[0]]["treatment"]["k_error"] = 0.4
    write(path, value)
    result_path = run / "result.json"
    result = subject._json(result_path)
    result["validation"]["evidence"] = subject.binding(path)
    write(result_path, result)
    done = subject._json(run / "WORK-COMPLETE.json")
    done["result_sha256"] = subject.sha(result_path)
    write(run / "WORK-COMPLETE.json", done)
    with pytest.raises(subject.ProbeComparisonError, match="producer arithmetic"):
        subject.compare(run, protocol, protocol_sha)


def test_split_identity_and_provenance_are_fail_closed(tmp_path: Path) -> None:
    run, protocol, protocol_sha = fixture(tmp_path)
    evidence_path = run / "selection-evidence.json"
    value = subject._json(evidence_path)
    value["case_ids"][0] = "wrong"
    write(evidence_path, value)
    result_path = run / "result.json"
    result = subject._json(result_path)
    result["selection"]["evidence"] = subject.binding(evidence_path)
    write(result_path, result)
    done = subject._json(run / "WORK-COMPLETE.json")
    done["result_sha256"] = subject.sha(result_path)
    write(run / "WORK-COMPLETE.json", done)
    with pytest.raises(subject.ProbeComparisonError, match="evidence inventory"):
        subject.compare(run, protocol, protocol_sha)
    protocol_value = subject._json(protocol)
    protocol_value["samples"]["sha256"] = "0" * 64
    write(protocol, protocol_value)
    with pytest.raises(subject.ProbeComparisonError, match="protocol SHA changed"):
        subject.compare(run, protocol, protocol_sha)


def test_rebound_raw_baseline_drift_fails_independent_replay(tmp_path: Path) -> None:
    run, protocol_path, protocol_sha = fixture(tmp_path)
    evidence_path = run / "selection-evidence.json"
    value = subject._json(evidence_path)
    value["rows"][0]["layers"][0]["baseline"]["k_error"] += 2e-10
    write(evidence_path, value)
    protocol = subject._json(protocol_path)
    mappings = subject._json(
        subject._local_input(protocol_path, protocol["frozen_mappings"], "mappings")
    )
    computed = subject._split(
        evidence_path,
        split="selection",
        fit_splits=["fit"],
        expected_ids=value["case_ids"],
        protocol=protocol,
        accepted=mappings["inner_probe"],
    )
    assert computed["baseline_replay_maximum_absolute_error"] > 1e-10
    result_path = run / "result.json"
    result = subject._json(result_path)
    result["selection"]["evidence"] = subject.binding(evidence_path)
    result["selection"]["summary"] = computed
    result["selection"]["baseline_replay"]["maximum_absolute_error"] = computed[
        "baseline_replay_maximum_absolute_error"
    ]
    write(result_path, result)
    work = subject._json(run / "WORK-COMPLETE.json")
    work["result_sha256"] = subject.sha(result_path)
    write(run / "WORK-COMPLETE.json", work)
    with pytest.raises(subject.ProbeComparisonError, match="baseline replay changed"):
        subject.compare(run, protocol_path, protocol_sha)
