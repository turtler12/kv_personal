#!/usr/bin/env python3
"""Named-split admission with a once-only FINAL measurement firewall.

Smoke/development preparation, selection, and token geometry are unchanged.
Final measurement requires the entire final gate, independently pinned wrapper
admission, and one canonical exclusive attempt before a final path is derived.
The measurement read marker does NOT authorize post-run final verification:
that mandatory reread needs a separately admitted verification-only successor after
measured final DONE, rather than a second measurement or a bypass of this gate.
No model weights, remote action, or GPU execution are admitted here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import final_evaluation_gate_v2 as final_gate


HERE = Path(__file__).resolve().parent
SCHEMA = "scale72-long-context-evaluation-case-admission/v3"
ROOT = Path("/home/ubuntu/cross-family-long-context-training-20261009")
FINAL_ATTEMPT_NAME = "evaluation-final-attempt-v1"
FINAL_WRAPPER_SCHEMA = "scale72-long-context-final-wrapper-admission/v3"
FINAL_GATE_SHA256 = "d598838d5c2def13ca22be998eee7b38b27f8c377adf6dfeaa1d31378eb9ba9c"
FINAL_SAFE_ARTIFACTS = (
    "FINAL-ADMITTED.json", "WRAPPER-ADMISSION.json", "RESERVED.json", "METADATA-ADMITTED.json",
    "MEASUREMENT-READ-RESERVED.json", "MEASUREMENT-READ-DONE.json",
)
PREPARATION_SCHEMA = "scale72-long-context-preparation/v1"
PREPARATION_CONFIG_SCHEMA = "scale72-long-context-preparation-config/v4"
FRESHNESS_SCHEMA = "scale72-long-context-original-host-freshness/v1"
SPLITS = {"smoke": 2, "development": 64, "final": 64}
ALL_PREPARATION_SPLITS = {"smoke", "train", "development", "final"}
BUDGETS = (8192, 16384, 32768, 49152, 65536)
CONTEXTS = {"original", "counterfactual", "permuted", "permuted_counterfactual"}
HISTORICAL_FRESHNESS_POLICY = {
    "required_original_host_audit": True,
    "expected_excluded_identities": 2326,
    "historical_union_sha256": "bfbe5510baeee746808e4496e9f94404ca7c48c1e6799e27ea18850caf616aac",
    "extension_generation_audit_sha256": "50c262591e18259d13fdab57e5c17cb648a8a040d660221b34510dc63bb9a0f4",
}
V4_SELECTION_POLICY = {
    **HISTORICAL_FRESHNESS_POLICY,
    "required_preflight_selection": True,
    "selection_is_outcome_independent": True,
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class AdmissionError(ValueError):
    """Raised before an unadmitted private split is read."""


@dataclass(frozen=True)
class FinalAdmissionRequest:
    """Three external gate roots plus a live, source-admitted wrapper guard.

    The wrapper receipt digest protects integrity only: it may be computed by
    the same process after acquiring its leases. Its source digest is frozen by
    the admitting caller, whose reviewed guard must verify the actual machine,
    current source bytes and still-held lease descriptors against the receipt.
    """
    artifacts: Mapping[str, bytes]
    pins: final_gate.FinalGatePins
    replay_inputs: final_gate.DevelopmentReplayInputs
    wrapper_admission: bytes
    expected_wrapper_admission_sha256: str | None
    expected_wrapper_source_sha256: str | None
    verify_live_wrapper: Callable[[Mapping[str, Any]], None] | None


@dataclass(frozen=True)
class FinalAttemptEvidence:
    directory: Path
    preparation: Path
    reservation_sha256: str
    gate_sha256: str
    wrapper_admission_sha256: str
    metadata_admission_sha256: str | None = None


@dataclass(frozen=True)
class PreparationEvidence:
    """Hash-only result of v4/freshness metadata admission."""

    config: Mapping[str, Any]
    config_sha256: str
    projection_sha256: str
    preparation_done_sha256: str
    freshness_attestation_sha256: str
    freshness_done_sha256: str
    named_private_cases_path: Path
    named_private_cases_sha256: str
    split: str
    preparer_path: Path
    final_attempt: FinalAttemptEvidence | None = None


@dataclass(frozen=True)
class AdmittedEvaluationCases:
    """Selected private cases plus a non-text projection and independent geometry."""

    split: str
    cases_by_budget: Mapping[int, Sequence[Mapping[str, Any]]]
    safe_projection: Mapping[str, Any]
    geometry: Mapping[tuple[int, int], Mapping[str, int]]
    evidence: PreparationEvidence


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AdmissionError(message)


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.fullmatch(value))


def _read_json(path: Path) -> Mapping[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"metadata artifact is absent: {path.name}")
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f"metadata artifact is not an object: {path.name}")
    return value


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "reviewed preparation helper cannot load")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _verify_source_manifest(preparer: Any, path: Path, expected_sha256: str) -> Mapping[str, str]:
    require(callable(getattr(preparer, "verify_v4_source_manifest", None)), "v4 preparer verifier ABI differs")
    files = preparer.verify_v4_source_manifest(path, expected_sha256)
    require(isinstance(files, Mapping) and bool(files) and all(is_sha256(value) for value in files.values()),
            "v4 preparation source manifest differs")
    return files


def _verify_selection(
    preparer: Any, *, config: Mapping[str, Any], selection: Path, selection_done: Path,
    selection_reservation: Path, selector_source: Path,
) -> None:
    require(callable(getattr(preparer, "verify_selection_chain", None)), "v4 selection verifier ABI differs")
    selected = preparer.verify_selection_chain(
        selection_path=selection,
        done_path=selection_done,
        done_sha256=config.get("selection_done_sha256"),
        reservation_path=selection_reservation,
        selector_source=selector_source,
        selector_source_sha256=config.get("selector_source_sha256"),
        candidate_projection_sha256=config.get("candidate_projection_sha256"),
    )
    require(
        sha(selection) == config.get("selection_sha256")
        and selected.get("selection_sha256") == config.get("selected_rows_sha256"),
        "v4 selection binding differs from preparation config",
    )


def _admit_preparation_split(
    *, split: str, preparation: Path, audit: Path, expected_auditor_sha256: str,
    public_manifest: Path, preparer_path: Path, source_manifest: Path,
    selection: Path, selection_done: Path, selection_reservation: Path, selector_source: Path,
) -> PreparationEvidence:
    """Validate metadata only, then return exactly one split's declared file path.

    No private-case path is derived until every metadata proof below passes.  This
    function intentionally does not hash or open the returned private file.
    Final callers reach this private helper only after the gate/reservation.
    """

    require(split in SPLITS, "evaluation split is not admitted")
    require(is_sha256(expected_auditor_sha256), "freshness auditor digest differs")
    paths = {
        "config": preparation / "config.json",
        "projection": preparation / "projection.json",
        "done": preparation / "DONE.json",
        "attestation": audit / "ATTESTATION.json",
        "audit_done": audit / "DONE.json",
    }
    config, projection, done, attestation, audit_done = (_read_json(paths[name]) for name in paths)
    require(
        config.get("schema_version") == PREPARATION_CONFIG_SCHEMA
        and config.get("budgets") == list(BUDGETS)
        and config.get("max_new_tokens") == 8
        and config.get("historical_freshness_policy") == V4_SELECTION_POLICY
        and isinstance(config.get("splits"), Mapping)
        and set(config["splits"]) == ALL_PREPARATION_SPLITS
        and config["splits"].get(split, {}).get("bases") == SPLITS[split],
        "v4 preparation config/split inventory differs",
    )
    require(
        done.get("schema_version") == PREPARATION_SCHEMA
        and done.get("status") == "prepared_pending_freshness"
        and done.get("training_admissible") is False
        and done.get("config_sha256") == sha(paths["config"])
        and projection.get("config_sha256") == sha(paths["config"])
        and attestation.get("config_sha256") == sha(paths["config"])
        and done.get("source_manifest_sha256") == config.get("source_manifest_sha256")
        and projection.get("source_manifest_sha256") == config.get("source_manifest_sha256")
        and attestation.get("fresh_preparation_source_manifest_sha256") == config.get("source_manifest_sha256"),
        "preparation terminal/config chain differs",
    )
    require(
        attestation.get("schema_version") == FRESHNESS_SCHEMA
        and attestation.get("auditor_sha256") == expected_auditor_sha256
        and attestation.get("validation_passed") is True
        and audit_done.get("schema_version") == FRESHNESS_SCHEMA
        and audit_done.get("status") == "passed"
        and audit_done.get("validation_passed") is True
        and audit_done.get("attestation_sha256") == sha(paths["attestation"])
        and attestation.get("projection_sha256") == sha(paths["projection"])
        and audit_done.get("projection_sha256") == sha(paths["projection"])
        and attestation.get("preparation_done_sha256") == sha(paths["done"])
        and audit_done.get("preparation_done_sha256") == sha(paths["done"]),
        "freshness-v2 attestation chain differs",
    )
    private = done.get("private_artifacts_sha256")
    expected_private = {f"private/{name}-cases.jsonl" for name in ALL_PREPARATION_SPLITS}
    require(
        isinstance(private, Mapping)
        and set(private) == expected_private
        and projection.get("private_artifacts_sha256") == private
        and all(is_sha256(value) for value in private.values()),
        "declared private split inventory differs",
    )
    require(
        attestation.get("fresh_identities") == 388
        and attestation.get("historical_overlap") == 0
        and attestation.get("internal_split_overlap") == 0
        and attestation.get("excluded_identities") == HISTORICAL_FRESHNESS_POLICY["expected_excluded_identities"]
        and attestation.get("historical_union_sha256") == HISTORICAL_FRESHNESS_POLICY["historical_union_sha256"]
        and attestation.get("extension_generation_audit_sha256") == HISTORICAL_FRESHNESS_POLICY["extension_generation_audit_sha256"]
        and attestation.get("projection_sha256") == sha(paths["projection"]),
        "freshness-v2 result differs",
    )
    require(sha(public_manifest) == config.get("public_model_manifest_sha256"),
            "public manifest differs from preparation")
    require(preparer_path.name == "prepare_campaign_v4.py" and preparer_path.is_file(),
            "v4 preparer path differs")
    preparer = _load_module(preparer_path, "_evaluation_v4_preparer")
    source_manifest_sha256 = config.get("source_manifest_sha256")
    require(is_sha256(source_manifest_sha256), "v4 source manifest digest differs")
    assert isinstance(source_manifest_sha256, str)
    source_files = _verify_source_manifest(preparer, source_manifest, source_manifest_sha256)
    require(config.get("source_files_sha256") == source_files, "v4 preparation source closure differs")
    _verify_selection(preparer, config=config, selection=selection, selection_done=selection_done,
                      selection_reservation=selection_reservation, selector_source=selector_source)
    assert isinstance(private, Mapping)
    relative = f"private/{split}-cases.jsonl"
    # This is the sole private path this function may return. It is not opened.
    return PreparationEvidence(
        config=config,
        config_sha256=sha(paths["config"]),
        projection_sha256=sha(paths["projection"]),
        preparation_done_sha256=sha(paths["done"]),
        freshness_attestation_sha256=sha(paths["attestation"]),
        freshness_done_sha256=sha(paths["audit_done"]),
        named_private_cases_path=preparation / relative,
        named_private_cases_sha256=str(private[relative]),
        split=split,
        preparer_path=preparer_path,
    )


def _write_receipt(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("xb") as stream:
        stream.write(final_gate.canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    path.chmod(0o400)


def _verified_gate(request: FinalAdmissionRequest | None) -> tuple[FinalAdmissionRequest, dict[str, Any]]:
    require(isinstance(request, FinalAdmissionRequest), "final measurement requires the full gate request")
    assert isinstance(request, FinalAdmissionRequest)
    require(Path(final_gate.__file__).resolve() == HERE / "final_evaluation_gate_v2.py"
            and sha(Path(final_gate.__file__)) == FINAL_GATE_SHA256, "final gate source differs")
    result = final_gate.verify_final_admission(
        artifacts=request.artifacts, pins=request.pins, replay_inputs=request.replay_inputs)
    return request, result


def _verified_wrapper(
    request: FinalAdmissionRequest, gate_result: Mapping[str, Any], *, preparation: Path,
) -> Mapping[str, Any]:
    require(is_sha256(request.expected_wrapper_admission_sha256)
            and type(request.wrapper_admission) is bytes
            and final_gate.sha_bytes(request.wrapper_admission) == request.expected_wrapper_admission_sha256,
            "final wrapper receipt integrity differs")
    require(is_sha256(request.expected_wrapper_source_sha256) and callable(request.verify_live_wrapper),
            "frozen wrapper source and live admission guard are required")
    wrapper = final_gate._object(request.wrapper_admission, name="final wrapper admission")
    require(set(wrapper) == {
        "schema_version", "campaign_root", "preparation_directory", "protocol_sha256",
        "machine_id_sha256", "host_admission_sha256", "lease_admission_sha256",
        "source_manifest_sha256", "source_sha256", "created_at", "execution_mode",
        "separate_process", "cpu_only", "cuda_initialized", "worker_pid",
        "development_done_sha256", "verification_done_sha256",
    }, "final wrapper admission fields differ")
    require(wrapper["schema_version"] == FINAL_WRAPPER_SCHEMA
            and wrapper["campaign_root"] == str(ROOT)
            and wrapper["preparation_directory"] == str(preparation)
            and wrapper["protocol_sha256"] == gate_result["protocol_sha256"]
            and wrapper["development_done_sha256"] == gate_result["development_done_sha256"]
            and wrapper["verification_done_sha256"] == gate_result["verification_done_sha256"]
            and wrapper["machine_id_sha256"] == final_gate.MACHINE_SHA256
            and wrapper["execution_mode"] == "gpu_evaluation_process"
            and wrapper["separate_process"] is False and wrapper["cpu_only"] is False
            and type(wrapper["cuda_initialized"]) is bool
            and wrapper["cuda_initialized"] is torch.cuda.is_initialized()
            and type(wrapper["worker_pid"]) is int and wrapper["worker_pid"] == os.getpid()
            and wrapper["source_manifest_sha256"]
            == gate_result["execution_process"]["source_manifest_sha256"]
            and all(is_sha256(wrapper[field]) for field in (
                "host_admission_sha256", "lease_admission_sha256", "source_manifest_sha256"))
            and type(wrapper["created_at"]) in {int, float}
            and math.isfinite(wrapper["created_at"]) and wrapper["created_at"] >= 0,
            "final wrapper host/lease/protocol binding differs")
    protocol = final_gate._object(request.artifacts["protocol"], name="protocol")
    sources = wrapper["source_sha256"]
    expected = {
        "gate": FINAL_GATE_SHA256, "admitter": sha(Path(__file__)),
        "materializer": sha(HERE / "materialize_admitted_evaluation_v5.py"),
        "checkpoint_admitter": sha(HERE / "admit_training_checkpoints_v4.py"),
        "host_admission": sha(HERE / "evaluation_host_admission_v3.py"),
        "executor": protocol["development_executor_sha256"],
        "development_wrapper": sha(HERE / "run_evaluation_campaign_v3.py"),
        "development_verifier": protocol["verification_producer_sha256"],
        "final_verifier": sha(HERE / "audit_final_evaluation_stage_v3.py"),
    }
    require(isinstance(sources, dict) and set(sources) == set(expected) | {"wrapper"}
            and sources["wrapper"] == request.expected_wrapper_source_sha256
            and all(sources[key] == digest for key, digest in expected.items()),
            "final wrapper source closure differs")
    assert request.verify_live_wrapper is not None
    request.verify_live_wrapper(wrapper)
    require(ROOT.is_absolute() and ROOT.resolve() == ROOT and ROOT.is_dir()
            and preparation.is_absolute() and preparation.resolve() == preparation
            and preparation.is_relative_to(ROOT) and preparation != ROOT,
            "final wrapper campaign/preparation directory differs")
    return wrapper


def _reserve_final_attempt(
    *, request: FinalAdmissionRequest | None, preparation: Path,
) -> FinalAttemptEvidence:
    # Nothing involving a final attempt/private path occurs before full replay.
    request, gate_result = _verified_gate(request)
    _verified_wrapper(request, gate_result, preparation=preparation)
    directory = ROOT / FINAL_ATTEMPT_NAME
    directory.mkdir(mode=0o700)  # Canonical campaign-wide once-only reservation.
    _write_receipt(directory / "FINAL-ADMITTED.json", gate_result)
    with (directory / "WRAPPER-ADMISSION.json").open("xb") as stream:
        stream.write(request.wrapper_admission)
        stream.flush()
        os.fsync(stream.fileno())
    (directory / "WRAPPER-ADMISSION.json").chmod(0o400)
    gate_sha = sha(directory / "FINAL-ADMITTED.json")
    wrapper_sha = sha(directory / "WRAPPER-ADMISSION.json")
    _write_receipt(directory / "RESERVED.json", {
        "schema_version": SCHEMA, "status": "reserved", "purpose": "final-measurement",
        "created_at": time.time(), "protocol_sha256": gate_result["protocol_sha256"],
        "final_gate_sha256": gate_sha, "wrapper_admission_sha256": wrapper_sha,
        "admitter_sha256": sha(Path(__file__)), "private_measurement_read_started": False,
    })
    return FinalAttemptEvidence(directory, preparation, sha(directory / "RESERVED.json"), gate_sha, wrapper_sha)


def _final_failure(attempt: FinalAttemptEvidence, error: BaseException) -> None:
    path = attempt.directory / "FAILED.json"
    if not path.exists():
        _write_receipt(path, {
            "schema_version": SCHEMA, "purpose": "final-measurement", "status": "failed",
            "failed_at": time.time(), "reservation_sha256": attempt.reservation_sha256,
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "partial_artifacts_preserved": True,
        })


def _metadata_binding(evidence: PreparationEvidence) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA, "split": evidence.split,
        "preparation_config_sha256": evidence.config_sha256,
        "preparation_projection_sha256": evidence.projection_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_attestation_sha256": evidence.freshness_attestation_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256,
        "input_private_cases_sha256": evidence.named_private_cases_sha256,
    }


def admit_named_split(
    *, split: str, preparation: Path, audit: Path, expected_auditor_sha256: str,
    public_manifest: Path, preparer_path: Path, source_manifest: Path,
    selection: Path, selection_done: Path, selection_reservation: Path, selector_source: Path,
    final_request: FinalAdmissionRequest | None = None,
) -> PreparationEvidence:
    """Final: full gate → wrapper proof → exclusive attempt → original metadata checks."""
    require(split in SPLITS, "evaluation split is not admitted")
    attempt = None
    if split == "final":
        attempt = _reserve_final_attempt(request=final_request, preparation=preparation)
    else:
        require(final_request is None, "nonfinal admission must not consume final permission")
    try:
        evidence = _admit_preparation_split(
            split=split, preparation=preparation, audit=audit, expected_auditor_sha256=expected_auditor_sha256,
            public_manifest=public_manifest, preparer_path=preparer_path, source_manifest=source_manifest,
            selection=selection, selection_done=selection_done, selection_reservation=selection_reservation,
            selector_source=selector_source)
        if attempt is not None:
            gate_result = _read_json(attempt.directory / "FINAL-ADMITTED.json")
            require(all(proof["full_freshness_attestation_sha256"] == evidence.freshness_attestation_sha256
                        for proof in gate_result["fixed_configuration_provenance"].values()),
                    "final preparation differs from the development freshness admission")
            _write_receipt(attempt.directory / "METADATA-ADMITTED.json", {
                **_metadata_binding(evidence), "final_gate_sha256": attempt.gate_sha256,
                "final_reservation_sha256": attempt.reservation_sha256,
            })
            attempt = replace(attempt, metadata_admission_sha256=sha(attempt.directory / "METADATA-ADMITTED.json"))
            evidence = replace(evidence, final_attempt=attempt)
        return evidence
    except BaseException as error:
        if attempt is not None:
            _final_failure(attempt, error)
        raise


def _verify_measurement_attempt(
    evidence: PreparationEvidence, request: FinalAdmissionRequest | None,
) -> FinalAttemptEvidence:
    # Repeating the same-process GPU replay closes the public load entry point as well:
    # a fabricated PreparationEvidence is never permission to open final data.
    request, result = _verified_gate(request)
    attempt = evidence.final_attempt
    require(isinstance(attempt, FinalAttemptEvidence), "final preparation has no reserved measurement attempt")
    assert isinstance(attempt, FinalAttemptEvidence)
    _verified_wrapper(request, result, preparation=attempt.preparation)
    require(attempt.directory == ROOT / FINAL_ATTEMPT_NAME and not attempt.directory.is_symlink()
            and not (attempt.directory / "FAILED.json").exists(), "final measurement attempt is absent or failed")
    require(evidence.named_private_cases_path == attempt.preparation / "private/final-cases.jsonl",
            "final private path differs from the reserved preparation")
    expected_hashes = {
        "RESERVED.json": attempt.reservation_sha256, "FINAL-ADMITTED.json": attempt.gate_sha256,
        "WRAPPER-ADMISSION.json": attempt.wrapper_admission_sha256,
        "METADATA-ADMITTED.json": attempt.metadata_admission_sha256,
    }
    for name, digest in expected_hashes.items():
        path = attempt.directory / name
        require(is_sha256(digest) and path.is_file() and not path.is_symlink() and sha(path) == digest,
                "final measurement receipt hash differs")
    require(attempt.gate_sha256 == final_gate.sha_bytes(final_gate.canonical_bytes(result) + b"\n")
            and attempt.wrapper_admission_sha256 == request.expected_wrapper_admission_sha256,
            "final measurement receipts differ from independently verified permission")
    metadata = _read_json(attempt.directory / "METADATA-ADMITTED.json")
    require(metadata == {**_metadata_binding(evidence), "final_gate_sha256": attempt.gate_sha256,
                         "final_reservation_sha256": attempt.reservation_sha256},
            "final prepared metadata binding differs")
    return attempt


def _ids(tokenizer: Any, text: str) -> list[int]:
    values = list(tokenizer.encode(text, add_special_tokens=False))
    require(bool(values) and all(type(value) is int and value >= 0 for value in values),
            "pinned tokenizer returned invalid token IDs")
    return values


def _load_preparation_cases(path: Path, *, expected_sha256: str) -> list[Mapping[str, Any]]:
    require(path.is_file() and not path.is_symlink(), "admitted private split is absent")
    require(sha(path) == expected_sha256, "admitted named private split hash differs")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    require(bool(rows) and all(isinstance(row, dict) for row in rows), "admitted private split JSONL differs")
    return rows


def _question_module(evidence: PreparationEvidence) -> Any:
    source_files = evidence.config.get("source_files_sha256", {})
    path = evidence.preparer_path.with_name("prepare_cases.py")
    require(path.is_file() and not path.is_symlink()
            and source_files.get(path.name) == sha(path), "question helper bytes differ from v4 preparation")
    module = _load_module(path, "_evaluation_prepare_cases")
    require(callable(getattr(module, "questions_for_case", None)), "question helper ABI differs")
    return module


def _regenerated_questions(case: Mapping[str, Any], *, helper: Any, target: Any) -> list[dict[str, Any]]:
    base = dict(case)
    regenerated = helper.questions_for_case(base)
    stored = case.get("questions")
    require(isinstance(stored, list) and len(stored) == 8 and len(regenerated) == 8,
            "prepared question inventory differs")
    assert isinstance(stored, list)
    colors = {item["answer"] for item in regenerated} | {item["wrong_answer"] for item in regenerated}
    eos = getattr(target, "eos_token_id", None)
    require(type(eos) is int and eos >= 0, "pinned target tokenizer EOS differs")
    color_ids = {color: _ids(target, color) for color in colors}
    require(all(len(ids) == 1 and ids[0] != eos for ids in color_ids.values())
            and len({ids[0] for ids in color_ids.values()}) == len(color_ids),
            "pinned tokenizer answer-token geometry differs")
    target_prefix = _ids(target, str(case["prefix"]))
    result: list[dict[str, Any]] = []
    for question, recorded in zip(regenerated, stored, strict=True):
        suffix = _ids(target, question["suffix"])
        require(_ids(target, str(case["prefix"]) + question["suffix"]) == target_prefix + suffix,
                "target tokenizer crosses prefix/question boundary")
        for key in ("answer", "wrong_answer"):
            require(_ids(target, question["suffix"] + question[key]) == suffix + color_ids[question[key]],
                    "target tokenizer crosses question/answer boundary")
        complete = {**question, "suffix_tokens": len(suffix),
                    "answer_token_id": color_ids[question["answer"]][0],
                    "wrong_answer_token_id": color_ids[question["wrong_answer"]][0],
                    "target_total_tokens": len(target_prefix) + len(suffix) + 8}
        require(recorded == complete, "regenerated question differs from prepared question")
        result.append(complete)
    return result


def _geometry(case: Mapping[str, Any], *, source: Any, target: Any, question: Mapping[str, Any]) -> dict[str, int]:
    values = {
        "source_tokens": len(_ids(source, str(case["prefix"]))),
        "wrong_source_tokens": len(_ids(source, str(case["wrong_prefix"]))),
        "target_prefix_tokens": len(_ids(target, str(case["prefix"]))),
        "wrong_target_prefix_tokens": len(_ids(target, str(case["wrong_prefix"]))),
        "suffix_tokens": len(_ids(target, str(question["suffix"]))),
        "empty_tokens": len(_ids(target, str(question["empty"]))),
    }
    require(
        values["source_tokens"] == case.get("source_tokens")
        and values["wrong_source_tokens"] == case.get("wrong_source_tokens")
        and values["target_prefix_tokens"] == case.get("target_prefix_tokens")
        and values["wrong_target_prefix_tokens"] == case.get("wrong_target_prefix_tokens")
        and values["suffix_tokens"] == question.get("suffix_tokens"),
        "retokenized case geometry differs",
    )
    return values


def _load_admitted_content(
    evidence: PreparationEvidence, *, tokenizer_loader: Callable[[Mapping[str, Any]], tuple[Any, Any]],
) -> AdmittedEvaluationCases:
    """Hash/read only the admitted split, regenerate its questions, and retokenize geometry."""

    require(evidence.split in SPLITS, "split evidence is not admissible")
    rows = _load_preparation_cases(evidence.named_private_cases_path, expected_sha256=evidence.named_private_cases_sha256)
    source, target = tokenizer_loader(evidence.config)
    helper = _question_module(evidence)
    selected: dict[int, list[Mapping[str, Any]]] = {budget: [] for budget in BUDGETS}
    geometry: dict[tuple[int, int], Mapping[str, int]] = {}
    grouped: dict[tuple[int, str], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        require(row.get("total_token_budget") in BUDGETS and isinstance(row.get("base_id"), str)
                and row.get("context_name") in CONTEXTS, "prepared split row grouping differs")
        key = (int(row["total_token_budget"]), str(row["base_id"]))
        contexts = grouped.setdefault(key, {})
        require(row["context_name"] not in contexts, "prepared split context repeats")
        contexts[str(row["context_name"])] = row
    for budget in BUDGETS:
        for (found_budget, _base), contexts in grouped.items():
            if found_budget != budget:
                continue
            require(set(contexts) == CONTEXTS, "prepared split omits a frozen context")
            original = contexts["original"]
            questions = _regenerated_questions(original, helper=helper, target=target)
            matches = [item for item in questions if all(item[key] == original.get(key)
                       for key in ("suffix", "empty", "answer", "wrong_answer"))]
            require(len(matches) == 1, "generator-selected evaluation question is absent or ambiguous")
            question = matches[0]
            value = _geometry(original, source=source, target=target, question=question)
            require(
                original.get("max_new_tokens") == 8
                and question["target_total_tokens"] == value["target_prefix_tokens"] + value["suffix_tokens"] + 8
                and original.get("target_prefix_tokens", 0) + original.get("max_question_suffix_tokens", -1) + 8
                + original.get("unused_budget_tokens", -1) == budget,
                "selected evaluation budget geometry differs",
            )
            selected[budget].append(original)
            geometry[(budget, int(original.get("base_index", -1)))] = value
    # Import only after verified private content is resident. This module is pure
    # and creates the strict selected-case hashes and no-text projection.
    materializer = _load_module(HERE / "prepare_evaluation_cases_v1.py", "_evaluation_materializer")
    cases = materializer.materialize_split(rows, split=evidence.split)
    projection = materializer.hash_projection(split=evidence.split, materialized=cases)
    for budget in BUDGETS:
        require(len(selected[budget]) == SPLITS[evidence.split], "selected geometry count differs")
        selected[budget].sort(key=lambda row: int(row["base_index"]))
        require([int(row["base_index"]) for row in selected[budget]] == list(range(SPLITS[evidence.split])),
                "selected geometry base order differs")
    require(set(geometry) == {(budget, base) for budget in BUDGETS for base in range(SPLITS[evidence.split])},
            "independent selected geometry coverage differs")
    return AdmittedEvaluationCases(evidence.split, cases, projection, geometry, evidence)


def load_admitted_split(
    evidence: PreparationEvidence, *, tokenizer_loader: Callable[[Mapping[str, Any]], tuple[Any, Any]],
    final_request: FinalAdmissionRequest | None = None,
) -> AdmittedEvaluationCases:
    """Read one admitted measurement split; no audit-only final reread is implied."""
    require(evidence.split in SPLITS, "split evidence is not admissible")
    if evidence.split != "final":
        require(evidence.final_attempt is None and final_request is None,
                "nonfinal loading must not consume final permission")
        return _load_admitted_content(evidence, tokenizer_loader=tokenizer_loader)
    attempt = _verify_measurement_attempt(evidence, final_request)
    # Exclusive read reservation is before the first final-private stat/hash/open.
    _write_receipt(attempt.directory / "MEASUREMENT-READ-RESERVED.json", {
        "schema_version": SCHEMA, "purpose": "final-measurement", "status": "reserved",
        "started_at": time.time(), "metadata_admission_sha256": attempt.metadata_admission_sha256,
        "final_gate_sha256": attempt.gate_sha256, "input_private_cases_sha256": evidence.named_private_cases_sha256,
    })
    try:
        loaded = _load_admitted_content(evidence, tokenizer_loader=tokenizer_loader)
        _write_receipt(attempt.directory / "MEASUREMENT-READ-DONE.json", {
            "schema_version": SCHEMA, "purpose": "final-measurement", "status": "complete",
            "finished_at": time.time(),
            "read_reservation_sha256": sha(attempt.directory / "MEASUREMENT-READ-RESERVED.json"),
            "input_private_cases_sha256": evidence.named_private_cases_sha256,
            "selected_cases": sum(len(cases) for cases in loaded.cases_by_budget.values()),
            "safe_projection_sha256": hash_json(loaded.safe_projection),
            "independent_final_verification_still_required": True,
        })
        return loaded
    except BaseException as error:
        _final_failure(attempt, error)
        raise


def final_attempt_artifacts(evidence: PreparationEvidence) -> dict[str, Path]:
    """Exact aggregate-only export allowlist for an already completed measurement read."""
    attempt = evidence.final_attempt
    require(evidence.split == "final" and isinstance(attempt, FinalAttemptEvidence),
            "only final measurement has attempt receipts")
    assert isinstance(attempt, FinalAttemptEvidence)
    require(attempt.directory == ROOT / FINAL_ATTEMPT_NAME and not attempt.directory.is_symlink()
            and not (attempt.directory / "FAILED.json").exists(), "final measurement failed")
    paths = {name: attempt.directory / name for name in FINAL_SAFE_ARTIFACTS}
    require(all(path.is_file() and not path.is_symlink() for path in paths.values()),
            "final measurement receipt inventory is incomplete")
    return paths
