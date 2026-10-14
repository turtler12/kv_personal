#!/usr/bin/env python3
"""Write real selected-case artifacts only after named-split data admission.

Selected cases remain private on the executing host. Only the explicit hash and
geometry projection, case lock, and terminal/admission metadata may be exported.
GPU execution is admitted separately. Final measurement additionally requires
the full pinned development replay and one canonical final attempt. A later
independent CPU audit needs its own measured-DONE-bound verification entrypoint;
these measurement read markers do not authorize or forbid that separate audit.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import admit_evaluation_cases_v2 as admission
import evaluation_rows_v3 as rows
import prepare_evaluation_cases_v1 as selection


SCHEMA = "scale72-long-context-evaluation-case-materialization/v4"
ADMITTER_SHA256 = '17166bd3dea0c9db569d7720b73c16d687f1eb8c584c4ad513b41598c74412c0'
SAFE_ARTIFACTS = ("RESERVED.json", "ADMISSION.json", "projection.json", "geometry.json", "case-lock.json", "DONE.json")
FINAL_SAFE_ARTIFACTS = tuple(f"final-attempt/{name}" for name in admission.FINAL_SAFE_ARTIFACTS)


def safe_artifacts_for_split(split: str) -> tuple[str, ...]:
    rows.require(split in admission.SPLITS, "unknown materialized split")
    return SAFE_ARTIFACTS + (FINAL_SAFE_ARTIFACTS if split == "final" else ())


@dataclass(frozen=True)
class MaterializedCases:
    admitted: admission.AdmittedEvaluationCases
    output: Path
    selected_private_cases_sha256: str
    projection_sha256: str
    geometry_sha256: str
    materialization_done_sha256: str
    admission_sha256: str
    case_lock: Mapping[str, Any]
    final_gate_sha256: str | None = None
    final_reservation_sha256: str | None = None


def write_new(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("x") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    path.chmod(0o400)


def materialize(
    *, output: Path, split: str, preparation: Path, audit: Path, expected_auditor_sha256: str,
    public_manifest: Path, preparer_path: Path, source_manifest: Path,
    selection_path: Path, selection_done: Path, selection_reservation: Path, selector_source: Path,
    tokenizer_loader: Callable[[Mapping[str, Any]], tuple[Any, Any]],
    final_request: admission.FinalAdmissionRequest | None = None,
) -> MaterializedCases:
    """Admit metadata, then read exactly the named private split and reserve output.

    The tokenizer loader must be independently admitted by the future execution
    wrapper. It is injected here so this module never imports/loads model weights.
    """
    rows.require(split in admission.SPLITS, "unknown materialization split")
    if split == "final" and final_request is None:
        raise admission.AdmissionError("final measurement requires the full gate request")
    def verify_output() -> None:
        rows.require(output.is_absolute() and output.resolve() == output
                     and not output.exists() and not output.is_symlink() and output.parent.is_dir(),
                     "new canonical output with existing parent is required")
        if split == "final":
            rows.require(output.is_relative_to(admission.ROOT) and output != admission.ROOT,
                         "final output must stay in the admitted campaign")
    if split != "final":
        verify_output()
    rows.require(rows.sha(Path(admission.__file__)) == ADMITTER_SHA256,
                 "named-split admission source differs")
    rows.load_policy()
    evidence = admission.admit_named_split(
        split=split, preparation=preparation, audit=audit, expected_auditor_sha256=expected_auditor_sha256,
        public_manifest=public_manifest, preparer_path=preparer_path, source_manifest=source_manifest,
        selection=selection_path, selection_done=selection_done,
        selection_reservation=selection_reservation, selector_source=selector_source,
        final_request=final_request,
    )
    # In final mode even output-path inspection follows the full gate/attempt.
    try:
        verify_output()
        output.mkdir(mode=0o700)
    except BaseException as error:
        if evidence.final_attempt is not None:
            admission._final_failure(evidence.final_attempt, error)
        raise
    final_binding = {} if evidence.final_attempt is None else {
        "final_gate_sha256": evidence.final_attempt.gate_sha256,
        "final_reservation_sha256": evidence.final_attempt.reservation_sha256,
    }
    write_new(output / "RESERVED.json", {
        "schema_version": SCHEMA, "split": split, "created": time.time(),
        "input_private_cases_sha256": evidence.named_private_cases_sha256,
        "preparation_done_sha256": evidence.preparation_done_sha256,
        "freshness_done_sha256": evidence.freshness_done_sha256,
        "private_file_read_started": False, "model_or_gpu_admission_claimed": False,
        **final_binding,
    })
    try:
        proof = {
            "schema_version": SCHEMA, "split": split,
            "preparation_config_sha256": evidence.config_sha256,
            "preparation_projection_sha256": evidence.projection_sha256,
            "preparation_done_sha256": evidence.preparation_done_sha256,
            "freshness_attestation_sha256": evidence.freshness_attestation_sha256,
            "freshness_done_sha256": evidence.freshness_done_sha256,
            "input_private_cases_sha256": evidence.named_private_cases_sha256,
            "named_split_metadata_admitted_before_private_read": True,
            "evaluation_policy_sha256": rows.POLICY_SHA256,
            "helper_source_sha256": {
                "admitter": rows.sha(Path(admission.__file__)),
                "materializer": rows.sha(Path(__file__)),
                "case_selection": rows.sha(Path(selection.__file__)),
                "row_contract": rows.sha(Path(rows.__file__)),
                "frozen_schedule": rows.sha(Path(rows.frozen.__file__)),
            },
            "private_read_call_started": time.time(),
            "gpu_execution_admitted": False,
            **final_binding,
        }
        write_new(output / "ADMISSION.json", proof)
        loaded = admission.load_admitted_split(evidence, tokenizer_loader=tokenizer_loader,
                                              final_request=final_request)
        if split == "final":
            (output / "final-attempt").mkdir(mode=0o700)
            for name, path in admission.final_attempt_artifacts(evidence).items():
                destination = output / "final-attempt" / name
                with destination.open("xb") as stream:
                    stream.write(path.read_bytes())
                destination.chmod(0o400)
        private = output / "private"
        private.mkdir(mode=0o700)
        private_sha = selection.write_private_cases(private / "selected-cases.jsonl", loaded.cases_by_budget)
        write_new(output / "projection.json", loaded.safe_projection)
        geometry = {
            "schema_version": SCHEMA, "split": split,
            "records": [{"budget": budget, "base_index": index, **dict(value)}
                        for (budget, index), value in sorted(loaded.geometry.items())],
        }
        write_new(output / "geometry.json", geometry)
        lock = rows.lock_held_out_cases(output / "case-lock.json", split=split,
                                       cases_by_budget=loaded.cases_by_budget)
        safe_hashes = {name: rows.sha(output / name) for name in safe_artifacts_for_split(split) if name != "DONE.json"}
        done = {
            "schema_version": SCHEMA, "status": "materialized", "split": split,
            "completed": time.time(), "input_private_cases_sha256": evidence.named_private_cases_sha256,
            "selected_private_cases_sha256": private_sha,
            "private_artifacts_sha256": {"private/selected-cases.jsonl": private_sha},
            "safe_artifacts_sha256": safe_hashes,
            "selected_cases": len(rows.BUDGETS) * rows.MODE_BASES[split],
            "case_lock_content_sha256": rows.hash_json(lock),
            "independent_questions_and_geometry_reconstructed": True,
            "gpu_execution_admitted": False,
            **final_binding,
        }
        write_new(output / "DONE.json", done)
        return MaterializedCases(
            loaded, output, private_sha, safe_hashes["projection.json"], safe_hashes["geometry.json"],
            rows.sha(output / "DONE.json"), safe_hashes["ADMISSION.json"], lock,
            final_binding.get("final_gate_sha256"), final_binding.get("final_reservation_sha256"),
        )
    except BaseException as error:
        if evidence.final_attempt is not None:
            admission._final_failure(evidence.final_attempt, error)
        write_new(output / "FAILED.json", {
            "schema_version": SCHEMA, "split": split, "failed": time.time(),
            "error_type": type(error).__name__,
            "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": rows.sha(output / "RESERVED.json"),
            "all_partial_artifacts_preserved": True,
        })
        raise
