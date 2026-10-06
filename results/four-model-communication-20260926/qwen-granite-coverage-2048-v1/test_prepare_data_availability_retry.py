from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent


def load_preparer():
    spec = importlib.util.spec_from_file_location("qwen_coverage_2048_retry_preparer_tested", ROOT / "prepare_data_availability_retry.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_identity_extractors_cover_plural_metadata(tmp_path: Path) -> None:
    module = load_preparer()
    value = {
        "article_sha256": "a" * 64,
        "candidate_article_sha256s": ["b" * 64, "invalid"],
        "nested": [{"historical_article_sha256s": ["c" * 64]}],
    }
    assert module.article_identities(value) == {"a" * 64, "b" * 64, "c" * 64}
    path = tmp_path / "source.jsonl"
    path.write_text(json.dumps({"article_sha256": "a" * 64}) + "\n" + json.dumps({"article_identities": ["b" * 64]}) + "\n")
    assert module.identities_from_path(path) == {"a" * 64, "b" * 64}


def minimal_payload(module: Any) -> dict[str, Any]:
    rows = []
    for split, per in (("training", module.TRAIN_PER_STRATUM), ("candidate_validation", module.DEV_PER_STRATUM)):
        for bucket in module.BUCKETS:
            for stratum in module.STRATA:
                for index in range(per):
                    token = f"{split}:{bucket}:{stratum}:{index}"
                    rows.append({
                        "id": token,
                        "article_sha256": hashlib.sha256(token.encode()).hexdigest(),
                        "study_split": split,
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": stratum,
                        "render_checks": {"qwen3": {"prefix_tokens": 1}},
                    })
    train = [row for row in rows if row["study_split"] == "training"]
    dev = [row for row in rows if row["study_split"] == "candidate_validation"]
    ordered_ids = sorted(
        (row["id"] for row in train),
        key=lambda case_id: (hashlib.sha256(f"{module.SELECTION_SEED}:training-order:{case_id}".encode()).hexdigest(), case_id),
    )
    order = [{"step": index, "epoch": 1, "case_id": case_id} for index, case_id in enumerate(ordered_ids, 1)]
    wrong: dict[str, str] = {}
    evidence = []
    for bucket in module.BUCKETS:
        bucket_rows = [row for row in dev if row["prefix_bucket"] == bucket]
        for index, row in enumerate(bucket_rows):
            donor = bucket_rows[(index + 1) % len(bucket_rows)]
            wrong[row["id"]] = donor["id"]
            evidence.append({
                "case_id": row["id"], "case_article_sha256": row["article_sha256"],
                "donor_case_id": donor["id"], "donor_article_sha256": donor["article_sha256"],
                "prefix_bucket": bucket, "method": "cyclic_next_within_bucket",
            })
    source_raw = module.SOURCE_CASES * 36 * 2048 * 4
    native_raw = module.DEV_CASES * 64 * 49159 * 4
    endpoint_raw = 278_282_560
    raw = source_raw + native_raw + endpoint_raw
    serialized = math.ceil(raw * 1.10) + module.NEW_TENSOR_FILES * (2 << 20)
    projection = {
        "cases": module.SOURCE_CASES,
        "source_capture_files": module.SOURCE_CASES,
        "source_layers": 36,
        "source_width": 2048,
        "bytes_per_value": 4,
        "qwen_source_prefix_tokens": module.SOURCE_CASES,
        "source_capture_raw_bytes": source_raw,
        "minimum_prefix_tokens": 1,
        "maximum_prefix_tokens": 1,
        "native_reference_files": module.DEV_CASES,
        "native_reference_shape": [1, 64, 49159],
        "native_reference_raw_bytes": native_raw,
        "endpoint_checkpoint_files": 1,
        "endpoint_parameters": 69_079_040,
        "endpoint_checkpoint_raw_bytes": endpoint_raw,
        "optimizer_checkpoint_files": 0,
        "runtime_adamw_parameter_gradient_two_moment_bytes": 1_105_264_640,
        "new_tensor_files": module.NEW_TENSOR_FILES,
        "new_tensor_raw_bytes": raw,
        "serialized_tensor_bytes_upper_bound": serialized,
        "disk_reserve_bytes": module.DISK_RESERVE_BYTES,
        "minimum_free_bytes": serialized + module.DISK_RESERVE_BYTES,
    }
    payload = {
        "schema": "qwen-granite-coverage-2048-data-availability-audit/v1",
        "selection_seed": module.SELECTION_SEED,
        "runtime_seed": module.RUNTIME_SEED,
        "candidate_training_cases": train,
        "candidate_validation_cases": dev,
        "training_order": order,
        "training_order_sha256": module.canonical(order),
        "wrong_source_ids": wrong,
        "wrong_source_evidence": evidence,
        "selection_chronology": ["candidate_validation", "training"],
        "explicit_exposure_checks": {
            "accepted_fit_articles": 20, "accepted_fit_overlap": 0,
            "prior_generalization_articles": 64, "prior_generalization_overlap": 0,
            "accepted_extension_articles": 576, "accepted_extension_overlap": 0,
            "all_recorded_studies_excluded": True,
        },
        "storage_projection": projection,
        "source_prefix_tokens_total": module.SOURCE_CASES,
        "projected_new_tensor_raw_bytes": raw,
        "availability_only": True,
        "selection_outcome_blind": True,
        "outcome_fields_read_for_selection": False,
        "model_forward_performed": False,
        "dev_evaluation_performed": False,
        "tensor_cache_read": False,
        "gpu_used": False,
        "network_used": False,
        **module.FLAGS,
    }
    payload["payload_sha256"] = module.canonical(payload)
    return payload


def test_validation_accepts_exact_balanced_inventory() -> None:
    module = load_preparer()
    module.validate_selection(minimal_payload(module))


@pytest.mark.parametrize("mutation", [
    "duplicate", "unbalanced", "scope", "order", "donor", "storage",
    "reserve", "storage_missing", "storage_bool", "digest",
])
def test_validation_fails_closed(mutation: str) -> None:
    module = load_preparer()
    changed = copy.deepcopy(minimal_payload(module))
    if mutation == "duplicate":
        changed["candidate_validation_cases"][0]["article_sha256"] = changed["candidate_training_cases"][0]["article_sha256"]
    elif mutation == "unbalanced":
        changed["candidate_training_cases"][0]["granite_prefix_quantile_stratum"] = "q2"
    elif mutation == "scope":
        changed["tensor_cache_read"] = True
    elif mutation == "order":
        changed["training_order"][0]["step"] = 2
    elif mutation == "donor":
        case_id = changed["candidate_validation_cases"][0]["id"]
        changed["wrong_source_ids"][case_id] = case_id
    elif mutation == "storage":
        changed["storage_projection"]["new_tensor_files"] -= 1
    elif mutation == "reserve":
        changed["storage_projection"]["minimum_free_bytes"] -= 1
    elif mutation == "storage_missing":
        del changed["storage_projection"]["new_tensor_raw_bytes"]
    elif mutation == "storage_bool":
        changed["storage_projection"]["source_capture_raw_bytes"] = True
    else:
        changed["payload_sha256"] = "0" * 64
    if mutation != "digest":
        changed["payload_sha256"] = module.canonical({key: value for key, value in changed.items() if key != "payload_sha256"})
    with pytest.raises(module.AuditError):
        module.validate_selection(changed)


def test_dev_selection_precedes_train_and_shares_unavailable() -> None:
    module = load_preparer()
    calls = []
    unavailable = {"a" * 64}

    def select_matched(**kwargs):
        calls.append((kwargs["split"], kwargs["study_split"], kwargs["per_stratum"], kwargs["candidate_count"], kwargs["unavailable"]))
        assert kwargs["unavailable"] is unavailable
        return []

    coverage = SimpleNamespace(select_matched=select_matched)
    train, dev = module.select_candidates(
        coverage, proof={}, parquet=[], pin_path=Path("pin"), mesh_data=object(),
        rendering=object(), tokenizers={}, original_prepare=object(), unavailable=unavailable,
    )
    assert train == [] and dev == []
    assert calls == [
        ("dev", "candidate_validation", 8, 3900, unavailable),
        ("train", "training", 256, module.TRAIN_CANDIDATE_POOL, unavailable),
    ]


def test_dependency_and_prospective_pins_are_current() -> None:
    module = load_preparer()
    assert {name: module.binding(path)["sha256"] for name, path in module.dependency_paths().items()} == module.PINS
    inputs = json.loads((ROOT / "prospective-inputs-v1.json").read_text())
    accepted = module.validate_accepted_evidence(inputs)
    assert accepted["training_result"] == inputs["accepted_evidence_bindings"]["training_result"]
    assert accepted["evaluation_result"] == inputs["accepted_evidence_bindings"]["evaluation_result"]


def make_review(module: Any, root: Path) -> None:
    review = {
        "schema": "qwen-granite-coverage-2048-data-preparer-review/v1",
        "verdict": "APPROVE_METADATA_ONLY_DATA_PREPARER",
        "approved": True,
        "preparer": module.binding(root / "prepare_data.py"),
        "tests": module.binding(root / "test_prepare_data.py"),
        "plan": module.binding(root / "PLAN.md"),
        "prospective_inputs": module.binding(root / "prospective-inputs-v1.json"),
        "prospective_plan_review": module.binding(root / "prospective-plan-review-v1.json"),
        **module.FLAGS,
    }
    (root / "data-preparer-review-v1.json").write_text(json.dumps(review))


def make_retry_review(module: Any, root: Path) -> None:
    review = {
        "schema": "qwen-granite-coverage-2048-data-availability-retry-review/v1",
        "verdict": "APPROVE_EXACT_TRAIN_POOL_AVAILABILITY_RETRY",
        "approved": True,
        "retry_preparer": module.binding(root / "prepare_data_availability_retry.py"),
        "retry_tests": module.binding(root / "test_prepare_data_availability_retry.py"),
        "predecessor_preparer": module.binding(root / "prepare_data.py"),
        "predecessor_tests": module.binding(root / "test_prepare_data.py"),
        "predecessor_failure": module.binding(root / "data-availability-failure-v1.json"),
        "plan": module.binding(root / "PLAN.md"),
        "prospective_inputs": module.binding(root / "prospective-inputs-v1.json"),
        "prospective_plan_review": module.binding(root / "prospective-plan-review-v1.json"),
        **module.FLAGS,
    }
    (root / "data-preparer-availability-retry-review-v1.json").write_text(json.dumps(review))


def prospective_fixture(module: Any, root: Path) -> None:
    for name in (
        "prepare_data.py", "test_prepare_data.py", "prepare_data_availability_retry.py",
        "test_prepare_data_availability_retry.py", "data-availability-failure-v1.json", "PLAN.md",
        "prospective-inputs-v1.json", "prospective-plan-review-v1.json",
    ):
        (root / name).write_bytes((ROOT / name).read_bytes())
    inputs = json.loads((root / "prospective-inputs-v1.json").read_text())
    inputs["accepted_evidence_bindings"]["plan"] = module.binding(root / "PLAN.md")
    (root / "prospective-inputs-v1.json").write_text(json.dumps(inputs))
    plan_review = json.loads((root / "prospective-plan-review-v1.json").read_text())
    plan_review["inputs"]["plan"] = module.binding(root / "PLAN.md")
    plan_review["inputs"]["prospective_inputs"] = module.binding(root / "prospective-inputs-v1.json")
    (root / "prospective-plan-review-v1.json").write_text(json.dumps(plan_review))
    make_review(module, root)
    make_retry_review(module, root)


def test_prospective_validation_rejects_mutated_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    prospective_fixture(module, tmp_path)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module, "PLAN_SHA256", module.binding(tmp_path / "PLAN.md")["sha256"])
    monkeypatch.setattr(module, "INPUTS_SHA256", module.binding(tmp_path / "prospective-inputs-v1.json")["sha256"])
    monkeypatch.setattr(module, "REVIEW_SHA256", module.binding(tmp_path / "prospective-plan-review-v1.json")["sha256"])
    review = json.loads((tmp_path / "data-preparer-review-v1.json").read_text())
    review["approved"] = False
    (tmp_path / "data-preparer-review-v1.json").write_text(json.dumps(review))
    with pytest.raises(module.AuditError, match="data preparer review"):
        module.validate_prospective_inputs()


def test_prospective_validation_accepts_exact_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    prospective_fixture(module, tmp_path)
    monkeypatch.setattr(module, "HERE", tmp_path)
    monkeypatch.setattr(module, "PLAN_SHA256", module.binding(tmp_path / "PLAN.md")["sha256"])
    monkeypatch.setattr(module, "INPUTS_SHA256", module.binding(tmp_path / "prospective-inputs-v1.json")["sha256"])
    monkeypatch.setattr(module, "REVIEW_SHA256", module.binding(tmp_path / "prospective-plan-review-v1.json")["sha256"])
    observed = module.validate_prospective_inputs()
    assert observed["data_preparer_review"]["sha256"] == module.binding(tmp_path / "data-preparer-review-v1.json")["sha256"]


def test_retry_rejects_rebound_predecessor_pool_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    prospective_fixture(module, tmp_path)
    monkeypatch.setattr(module, "HERE", tmp_path)
    failure_path = tmp_path / "data-availability-failure-v1.json"
    failure = json.loads(failure_path.read_text())
    failure["reported_available_unique_train_articles"] = module.TRAIN_CANDIDATE_POOL + 1
    failure_path.write_text(json.dumps(failure))
    monkeypatch.setattr(module, "PREDECESSOR_FAILURE_SHA256", module.binding(failure_path)["sha256"])
    with pytest.raises(module.AuditError, match="predecessor availability failure"):
        module.validate_retry_prerequisites(
            plan=module.binding(tmp_path / "PLAN.md"),
            inputs=module.binding(tmp_path / "prospective-inputs-v1.json"),
            plan_review=module.binding(tmp_path / "prospective-plan-review-v1.json"),
        )


def test_retry_is_exactly_scoped_to_observed_pool_and_new_output_root() -> None:
    module = load_preparer()
    source = (ROOT / "prepare_data_availability_retry.py").read_text()
    assert module.TRAIN_CANDIDATE_POOL == 19436
    assert 'candidate_count=TRAIN_CANDIDATE_POOL' in source
    assert 'default=HERE / "data-audit-availability-retry-v1"' in source
    assert '"bound_role": "exhaustive_observed_train_article_availability"' in source
    assert '"scientific_cohort_change": False' in source
    assert module.PREDECESSOR_FAILURE_SHA256 == "29c016ed025dc60119291145a3922b8d4e694221603d1b7fc965fbe8a4f0dbfd"


def test_accepted_evidence_rejects_rebound_result(tmp_path: Path) -> None:
    module = load_preparer()
    inputs = json.loads((ROOT / "prospective-inputs-v1.json").read_text())
    source = Path(inputs["accepted_evidence_bindings"]["evaluation_result"]["path"])
    changed = json.loads(source.read_text())
    changed["training_performed"] = True
    changed_path = tmp_path / "result.json"
    changed_path.write_text(json.dumps(changed))
    inputs["accepted_evidence_bindings"]["evaluation_result"] = module.binding(changed_path)
    with pytest.raises(module.AuditError, match="accepted evidence"):
        module.validate_accepted_evidence(inputs)


def test_regular_binding_rejects_symlink(tmp_path: Path) -> None:
    module = load_preparer()
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(module.AuditError, match="regular file"):
        module.binding(link)


def test_regular_json_binding_and_semantics_use_one_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    path = tmp_path / "evidence.json"
    path.write_text('{"schema":"accepted"}')
    original = Path.read_bytes
    reads = 0

    def one_read(self: Path) -> bytes:
        nonlocal reads
        if self == path:
            reads += 1
            if reads > 1:
                return b'{"schema":"mutated"}'
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", one_read)
    value, observed = module.read_regular_json(path)
    assert reads == 1
    assert value == {"schema": "accepted"}
    assert observed["sha256"] == hashlib.sha256(b'{"schema":"accepted"}').hexdigest()


def test_validate_only_does_not_select_or_scan_exposures(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    monkeypatch.setattr(module, "exposure_registry", lambda: pytest.fail("exposure scan must not run"))
    monkeypatch.setattr(module, "validate_prospective_inputs", lambda: {"review": {}})
    monkeypatch.setattr(module, "verify_tokenizers", lambda _original: {"qwen3": {}, "granite": {}})
    monkeypatch.setattr(module, "verify_parquet", lambda _original: [{"path": "p"}])
    receipt = module.validate_only()
    assert receipt["cpu_validation_passed"] is True
    assert receipt["selection_performed"] is False
    assert receipt["tensor_values_read"] is False


def test_main_validate_only_emits_receipt(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    module = load_preparer()
    monkeypatch.setattr(module, "validate_only", lambda: {"schema": "receipt", "cpu_validation_passed": True})
    assert module.main(["--validate-only"]) == 0
    assert json.loads(capsys.readouterr().out) == {"schema": "receipt", "cpu_validation_passed": True}


def test_publish_is_atomic_on_mid_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_preparer()
    output = tmp_path / "data-audit-v1"
    original = module.write_once
    calls = 0

    def fail_second(path: Path, value: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("forced publication failure")
        original(path, value)

    monkeypatch.setattr(module, "write_once", fail_second)
    with pytest.raises(OSError, match="forced"):
        module.publish_outputs(output, {"a": 1}, {"b": 2}, {"c": 3})
    assert not output.exists()
    assert not list(tmp_path.glob(".data-audit-v1-*"))


def test_publish_refuses_existing_or_concurrent_destination(tmp_path: Path) -> None:
    module = load_preparer()
    output = tmp_path / "data-audit-v1"
    output.mkdir()
    marker = output / "marker"
    marker.write_text("preserve")
    with pytest.raises(FileExistsError):
        module.publish_outputs(output, {}, {}, {})
    assert marker.read_text() == "preserve"
    marker.unlink()
    output.rmdir()
    lock = tmp_path / ".data-audit-v1.publish.lock"
    lock.write_text("other publisher")
    with pytest.raises(FileExistsError):
        module.publish_outputs(output, {}, {}, {})
    assert not output.exists()
