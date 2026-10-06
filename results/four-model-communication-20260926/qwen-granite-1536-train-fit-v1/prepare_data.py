from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


BUCKETS = ("approximately-256", "approximately-512")
STRATA = ("q1", "q2", "q3", "q4")
CASES_PER_STRATUM = 8
SELECTION_SEED = 2026100301
RUNTIME_SEED = 2026100222
PLAN_SHA256 = "44696433ab13294836812f6b3f85e3f3b989270b0c6af848c73d1f322735f2bf"
INPUTS_SHA256 = "e7cb45cea8552c09c6d65baffafa3c93240236fa27f4ee8eebdc19c2df9bc29b"
PLAN_REVIEW_SHA256 = "80d81b441d75c4c2e8b6e2ee284df668e33ad84e98b3f7f95d11de89c74c7908"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}


class PrepareError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _read_regular(path: Path, *, parse_json: bool = True) -> tuple[Any, dict[str, Any]]:
    path = Path(os.path.abspath(path))
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as error:
        raise PrepareError(f"not a regular input: {path}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise PrepareError(f"not a regular input: {path}")
        chunks = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size
    ) or len(raw) != before.st_size:
        raise PrepareError(f"input changed while read: {path}")
    digest = hashlib.sha256(raw).hexdigest()
    value = json.loads(raw) if parse_json else raw
    return value, {"path": str(path), "bytes": len(raw), "sha256": digest}


def _same_content(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return left.get("bytes") == right.get("bytes") and left.get("sha256") == right.get("sha256")


def _false_flags(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise PrepareError(f"{label} flags changed")


def _resolve_binding(binding: Mapping[str, Any]) -> Path:
    path = Path(str(binding.get("path", "")))
    if not path.is_absolute():
        path = Path.cwd() / path
    _, observed = _read_regular(path, parse_json=False)
    if not _same_content(observed, binding):
        raise PrepareError(f"bound input changed: {path}")
    return path.resolve()


def validate_review(
    review: Mapping[str, Any], review_binding: Mapping[str, Any],
    plan_binding: Mapping[str, Any], inputs_binding: Mapping[str, Any],
    preparer_binding: Mapping[str, Any], tests_binding: Mapping[str, Any],
) -> None:
    expected = {
        "schema",
        "verdict",
        "approved",
        "preparer",
        "tests",
        "plan",
        "prospective_inputs",
        "prospective_plan_review",
        *FLAGS,
    }
    if set(review) != expected:
        raise PrepareError("preparer review keyset changed")
    if (
        review.get("schema") != "qwen-granite-1536-train-fit-data-preparer-review/v1"
        or review.get("verdict") != "APPROVE_TRAIN_ONLY_DATA_PREPARER"
        or review.get("approved") is not True
    ):
        raise PrepareError("preparer review not approved")
    _false_flags(review, "preparer review")
    for key, actual in (
        ("preparer", preparer_binding),
        ("tests", tests_binding),
        ("plan", plan_binding),
        ("prospective_inputs", inputs_binding),
        ("prospective_plan_review", review_binding),
    ):
        if not _same_content(review.get(key, {}), actual):
            raise PrepareError(f"preparer review {key} binding changed")


def validate_inputs(
    inputs: Mapping[str, Any], plan_review: Mapping[str, Any],
    *, plan_binding: Mapping[str, Any], inputs_binding: Mapping[str, Any],
    plan_review_binding: Mapping[str, Any],
) -> dict[str, Path]:
    if (
        inputs.get("schema") != "qwen-granite-1536-train-fit-prospective-inputs/v1"
        or inputs.get("status") != "PROSPECTIVE_ONLY_PENDING_INDEPENDENT_REVIEW"
    ):
        raise PrepareError("prospective inputs changed")
    _false_flags(inputs.get("flags", {}), "prospective inputs")
    selection = inputs.get("selection", {})
    if (
        selection.get("cases") != 64
        or selection.get("strata") != 8
        or selection.get("cases_per_stratum") != CASES_PER_STRATUM
        or selection.get("selection_seed") != SELECTION_SEED
        or selection.get("outcome_inputs_allowed") is not False
    ):
        raise PrepareError("selection declaration changed")
    if plan_binding.get("sha256") != PLAN_SHA256 or inputs_binding.get("sha256") != INPUTS_SHA256:
        raise PrepareError("prospective plan/input pin changed")
    if (
        plan_review_binding.get("sha256") != PLAN_REVIEW_SHA256
        or plan_review.get("schema") != "qwen-granite-1536-train-fit-prospective-plan-review/v1"
        or plan_review.get("verdict") != "APPROVE_FIXED_TRAIN_ONLY_FIT_DIAGNOSTIC_PLAN"
        or plan_review.get("approved") is not True
        or plan_review.get("implementation_and_data_freeze_allowed") is not True
        or plan_review.get("gpu_execution_approved") is not False
        or not _same_content(plan_review.get("plan", {}), plan_binding)
        or not _same_content(plan_review.get("prospective_inputs", {}), inputs_binding)
    ):
        raise PrepareError("prospective plan review changed")
    _false_flags(plan_review, "prospective plan review")
    evidence = inputs.get("accepted_evidence_bindings")
    if not isinstance(evidence, Mapping) or len(evidence) != 15:
        raise PrepareError("accepted evidence inventory changed")
    return {str(name): _resolve_binding(binding) for name, binding in evidence.items()}


def _rank(case_id: str) -> tuple[str, str]:
    value = f"qwen-granite-1536-train-fit-v1:{SELECTION_SEED}:{case_id}".encode()
    return hashlib.sha256(value).hexdigest(), case_id


def select_cases(data: Mapping[str, Any]) -> dict[str, Any]:
    if data.get("schema") != "qwen-granite-coverage-960-cases/v1":
        raise PrepareError("coverage data schema changed")
    training_ids = data.get("training_ids")
    cases = data.get("training_cases")
    order = data.get("training_order")
    if (
        not isinstance(training_ids, list)
        or len(training_ids) != 960
        or len(set(training_ids)) != 960
        or not isinstance(cases, list)
        or len(cases) != 960
        or not isinstance(order, list)
        or len(order) != 960
    ):
        raise PrepareError("TRAIN960 inventory changed")
    by_id: dict[str, Mapping[str, Any]] = {}
    for case in cases:
        if (
            not isinstance(case, Mapping)
            or not isinstance(case.get("id"), str)
            or case.get("split") != "train"
            or case.get("study_split") != "training"
            or case.get("prefix_bucket") not in BUCKETS
            or case.get("granite_prefix_quantile_stratum") not in STRATA
            or not isinstance(case.get("article_sha256"), str)
            or not isinstance(case.get("source_file_sha256"), Mapping)
        ):
            raise PrepareError("TRAIN case contract changed")
        by_id[str(case["id"])] = case
    if set(by_id) != set(training_ids):
        raise PrepareError("TRAIN identities changed")
    if len({str(case["article_sha256"]) for case in cases}) != 960:
        raise PrepareError("TRAIN article identities are not unique")
    steps: dict[str, int] = {}
    for step, row in enumerate(order, 1):
        if (
            not isinstance(row, Mapping)
            or row.get("step") != step
            or row.get("epoch") != 1
            or row.get("case_id") not in by_id
        ):
            raise PrepareError("TRAIN order changed")
        steps[str(row["case_id"])] = step
    if set(steps) != set(training_ids) or canonical(order) != data.get("training_order_sha256"):
        raise PrepareError("TRAIN order digest changed")

    records: list[dict[str, Any]] = []
    for bucket in BUCKETS:
        for stratum in STRATA:
            pool = [
                case for case in cases
                if case["prefix_bucket"] == bucket
                and case["granite_prefix_quantile_stratum"] == stratum
            ]
            if len(pool) != 120:
                raise PrepareError("TRAIN stratum count changed")
            for rank, case in enumerate(sorted(pool, key=lambda row: _rank(str(row["id"])))[:CASES_PER_STRATUM], 1):
                case_id = str(case["id"])
                records.append({
                    "case_id": case_id,
                    "article_sha256": case["article_sha256"],
                    "prefix_bucket": bucket,
                    "granite_prefix_quantile_stratum": stratum,
                    "stratum_hash_rank": rank,
                    "selection_hash": _rank(case_id)[0],
                    "original_training_step": steps[case_id],
                    "corpus_source_file_sha256": case["source_file_sha256"],
                    "case_record_sha256": canonical(case),
                    "render_checks": case["render_checks"],
                })
    if (
        len(records) != 64
        or len({row["case_id"] for row in records}) != 64
        or len({row["article_sha256"] for row in records}) != 64
    ):
        raise PrepareError("selected cohort changed")
    for bucket in BUCKETS:
        bucket_rows = [row for row in records if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            if donor["case_id"] == row["case_id"] or donor["article_sha256"] == row["article_sha256"]:
                raise PrepareError("wrong-source donor is not article-disjoint")
            row["wrong_source_case_id"] = donor["case_id"]
            row["wrong_source_article_sha256"] = donor["article_sha256"]
    ids = [row["case_id"] for row in records]
    return {
        "schema": "qwen-granite-1536-train-fit-selection/v1",
        "selection_basis": "TRAIN960_bucket_quartile_hash_order_only",
        "selection_seed": SELECTION_SEED,
        "runtime_seed": RUNTIME_SEED,
        "buckets": list(BUCKETS),
        "strata": list(STRATA),
        "cases_per_stratum": CASES_PER_STRATUM,
        "case_count": 64,
        "records": records,
        "records_sha256": canonical(records),
        "cases": [by_id[row["case_id"]] for row in records],
        "case_records_sha256": canonical([by_id[row["case_id"]] for row in records]),
        "selected_ids": ids,
        "selected_ids_sha256": canonical(ids),
        "wrong_source_plan": "cyclic_next_selected_case_within_prefix_bucket",
        "wrong_source_plan_sha256": canonical([
            {"case_id": row["case_id"], "wrong_source_case_id": row["wrong_source_case_id"]}
            for row in records
        ]),
        "dev_or_validation_rows_accessed": False,
        "loss_or_metric_outcomes_read": False,
        "selection_adaptive": False,
        **FLAGS,
    }


def build_operative_manifest(
    selection: Mapping[str, Any], source_manifest: Mapping[str, Any],
    physical: Mapping[str, Any], capture_acceptance: Mapping[str, Any],
    source_manifest_binding: Mapping[str, Any],
) -> dict[str, Any]:
    if (
        source_manifest.get("schema") != "qwen-granite-coverage-960-source-combined-manifest/v1"
        or source_manifest.get("training_cases") != 960
        or source_manifest.get("dev_cases") != 64
        or source_manifest.get("source_only") is not True
        or source_manifest.get("historical_files_rehashed") != 0
    ):
        raise PrepareError("accepted source manifest changed")
    _false_flags(source_manifest, "source manifest")
    records = source_manifest.get("records")
    if not isinstance(records, list) or len(records) != 1024:
        raise PrepareError("source manifest records changed")
    by_id = {row.get("case_id"): row for row in records if isinstance(row, Mapping)}
    if len(by_id) != 1024:
        raise PrepareError("source manifest identities changed")
    bindings = physical.get("new_tensor_bindings")
    if (
        physical.get("schema") != "qwen-granite-coverage-960-source-capture-physical-closure/v1"
        or physical.get("verdict") != "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE"
        or physical.get("new_tensor_files_rehashed") != 1024
        or physical.get("historical_files_rehashed") != 0
        or not isinstance(bindings, list)
        or len(bindings) != 1024
    ):
        raise PrepareError("capture physical closure changed")
    _false_flags(physical, "capture physical closure")
    physical_by_hash = {(row.get("bytes"), row.get("sha256")): row for row in bindings}
    operative = []
    for selected in selection["records"]:
        row = by_id.get(selected["case_id"])
        if (
            not isinstance(row, Mapping)
            or row.get("study_split") != "training"
            or row.get("provenance") != "coverage_960_new_source_capture"
            or row.get("dtype") != "torch.float32"
            or row.get("shape", [None, None, None])[0::2] != [36, 2048]
            or row.get("article_sha256") != selected["article_sha256"]
            or not isinstance(row.get("source_only_trace"), list)
            or len(row["source_only_trace"]) != 1
            or row["source_only_trace"][0].get("prefix_tokens_forwarded")
            != row["shape"][1]
        ):
            raise PrepareError("selected source record changed")
        accepted = physical_by_hash.get((row["file"]["bytes"], row["file"]["sha256"]))
        if accepted != row["file"]:
            raise PrepareError("selected source file not bound by accepted physical closure")
        operative.append(dict(row))
    if [row["case_id"] for row in operative] != selection["selected_ids"]:
        raise PrepareError("operative source order changed")
    if (
        capture_acceptance.get("schema") != "qwen-granite-coverage-960-source-capture-independent-acceptance/v1"
        or capture_acceptance.get("verdict") != "ACCEPT_VALID_SOURCE_CAPTURE_PHASE"
        or capture_acceptance.get("approved") is not True
        or not _same_content(capture_acceptance.get("source_manifest", {}), source_manifest_binding)
    ):
        raise PrepareError("capture acceptance changed")
    _false_flags(capture_acceptance, "capture acceptance")
    return {
        "schema": "qwen-granite-1536-train-fit-operative-source-manifest/v1",
        "source_manifest": dict(source_manifest_binding),
        "capture_acceptance": capture_acceptance["_binding"],
        "capture_physical_closure": {
            "bytes": physical["_binding"]["bytes"],
            "path": physical["_binding"]["path"],
            "sha256": physical["_binding"]["sha256"],
        },
        "records": operative,
        "case_ids": selection["selected_ids"],
        "case_ids_sha256": selection["selected_ids_sha256"],
        "cases": 64,
        "training_cases": 64,
        "dev_cases": 0,
        "source_tensor_values_read": False,
        "historical_source_files_rehashed": 0,
        "source_files_stat_only_at_execution": 64,
        **FLAGS,
    }


def _write_json(path: Path, value: Any) -> dict[str, Any]:
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"path": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def prepare(
    *, prospective_inputs: Path, prospective_review: Path, preparer_review: Path,
    tests: Path, source_manifest: Path, output: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    inputs, inputs_binding = _read_regular(prospective_inputs)
    plan_path = Path(__file__).resolve().parent / "PLAN.md"
    _, plan_binding = _read_regular(plan_path, parse_json=False)
    plan_review, plan_review_binding = _read_regular(prospective_review)
    evidence_paths = validate_inputs(
        inputs, plan_review, plan_binding=plan_binding, inputs_binding=inputs_binding,
        plan_review_binding=plan_review_binding,
    )
    preparer_path = Path(__file__).resolve()
    _, preparer_binding = _read_regular(preparer_path, parse_json=False)
    _, tests_binding = _read_regular(tests, parse_json=False)
    review, preparer_review_binding = _read_regular(preparer_review)
    validate_review(
        review, plan_review_binding, plan_binding, inputs_binding, preparer_binding, tests_binding
    )

    data, data_binding = _read_regular(evidence_paths["coverage_cases"])
    selection = select_cases(data)
    capture_result, capture_result_binding = _read_regular(evidence_paths["coverage_capture_result"])
    physical, physical_binding = _read_regular(evidence_paths["coverage_capture_physical_closure"])
    acceptance, acceptance_binding = _read_regular(evidence_paths["coverage_capture_acceptance"])
    manifest, manifest_binding = _read_regular(source_manifest)
    if (
        not _same_content(capture_result.get("combined_manifest", {}), manifest_binding)
        or not _same_content(acceptance.get("result", {}), capture_result_binding)
        or not _same_content(acceptance.get("physical_closure", {}), physical_binding)
        or not _same_content(acceptance.get("data", {}), data_binding)
    ):
        raise PrepareError("accepted capture crosslink changed")
    physical = dict(physical)
    physical["_binding"] = physical_binding
    acceptance = dict(acceptance)
    acceptance["_binding"] = acceptance_binding
    operative = build_operative_manifest(selection, manifest, physical, acceptance, manifest_binding)
    dependencies = {
        "schema": "qwen-granite-1536-train-fit-dependencies/v1",
        "plan": plan_binding,
        "prospective_inputs": inputs_binding,
        "prospective_plan_review": plan_review_binding,
        "preparer": preparer_binding,
        "tests": tests_binding,
        "preparer_review": preparer_review_binding,
        "accepted_evidence_bindings": inputs["accepted_evidence_bindings"],
        "source_manifest": manifest_binding,
        "selection_sha256": canonical(selection),
        "operative_source_manifest_sha256": canonical(operative),
        "selection_performed_before_any_outcome_or_tensor_value_read": True,
        "dev_rows_read_for_selection": False,
        "source_tensor_values_read": False,
        **FLAGS,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.stage-", dir=output.parent))
    lock = output.parent / f".{output.name}.publish.lock"
    lock_descriptor: int | None = None
    try:
        selection_binding = _write_json(stage / "selection-v1.json", selection)
        source_binding = _write_json(stage / "operative-source-manifest-v1.json", operative)
        dependencies["selection"] = selection_binding
        dependencies["operative_source_manifest"] = source_binding
        _write_json(stage / "dependency-bindings-v1.json", dependencies)
        fd = os.open(stage, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
        try:
            lock_descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as error:
            raise PrepareError(f"publication already in progress: {output}") from error
        if output.exists():
            raise PrepareError(f"output exists: {output}")
        stage.rename(output)
        parent_fd = os.open(output.parent, os.O_RDONLY)
        os.fsync(parent_fd)
        os.close(parent_fd)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
            lock.unlink(missing_ok=True)
    return selection, operative, dependencies


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prospective-inputs", type=Path, required=True)
    parser.add_argument("--prospective-review", type=Path, required=True)
    parser.add_argument("--preparer-review", type=Path, required=True)
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    prepare(
        prospective_inputs=args.prospective_inputs,
        prospective_review=args.prospective_review,
        preparer_review=args.preparer_review,
        tests=args.tests,
        source_manifest=args.source_manifest,
        output=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
