from __future__ import annotations

import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "prepare_availability.py"
SPEC = importlib.util.spec_from_file_location("matched_fresh_availability", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
availability = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = availability
SPEC.loader.exec_module(availability)


def article(number: int) -> str:
    return f"{number:064x}"


def row(split: str, bucket: str, stratum: str, number: int) -> dict[str, Any]:
    return {
        "id": f"{split}-{bucket}-{stratum}-{number}",
        "article_sha256": article(number),
        "split": split,
        "study_split": availability.SPLITS[split],
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {
            "qwen3": {"prefix_tokens": 256},
            "granite": {"prefix_tokens": 256},
        },
        "prompt": f"metadata-only-{number}",
    }


def universe() -> dict[str, dict[str, list[dict[str, Any]]]]:
    result = {
        split: {bucket: [] for bucket in availability.BUCKETS}
        for split in availability.SPLITS
    }
    number = 1
    for split in availability.SPLITS:
        for bucket in availability.BUCKETS:
            for stratum in availability.STRATA:
                for _ in range(3):
                    result[split][bucket].append(row(split, bucket, stratum, number))
                    number += 1
    return result


def validated() -> dict[str, Any]:
    return {
        "bindings": {
            "plan": {"path": "/plan", "bytes": 1, "sha256": "a" * 64},
            "prospective_inputs": {
                "path": "/inputs",
                "bytes": 1,
                "sha256": "b" * 64,
            },
            "prospective_plan_review": {
                "path": "/review",
                "bytes": 1,
                "sha256": "c" * 64,
            },
        },
        "lineage": {
            f"binding-{index}": {
                "path": f"/binding-{index}",
                "bytes": index,
                "sha256": f"{index:064x}",
            }
            for index in range(45)
        },
        "lineage_sha256": "d" * 64,
    }


def audit_snapshot() -> dict[str, Any]:
    return availability.build_payload(
        validated(),
        universe(),
        exposed_articles={article(999)},
        exposed_cases={"historical-case"},
        exposure_inputs=[{"path": "/history", "bytes": 1, "sha256": "f" * 64}],
        audit_only_inputs=[],
        dependency_receipt={"offline_tokenizers": True},
    )


def test_real_approved_contract_and_all_45_lineage_bindings_validate() -> None:
    observed = availability.validate_inputs()
    assert len(observed["lineage"]) == 45
    assert observed["lineage_sha256"] == availability.canonical(observed["lineage"])
    assert observed["inputs"]["availability_audit"]["audit_selects_cases"] is False
    assert (
        observed["bindings"]["identity_extraction_clarification"]["sha256"]
        == availability.IDENTITY_CLARIFICATION_SHA256
    )


def test_happy_payload_freezes_separate_audit_only_inventories() -> None:
    candidates = universe()
    exposed_row = candidates["train"][availability.BUCKETS[0]][0]
    payload = availability.build_payload(
        validated(),
        candidates,
        exposed_articles={exposed_row["article_sha256"]},
        exposed_cases={exposed_row["id"]},
        exposure_inputs=[{"path": "/exposure", "bytes": 1, "sha256": "e" * 64}],
        audit_only_inputs=[],
        dependency_receipt={"offline_tokenizers": True},
    )
    assert payload["schema"] == availability.AUDIT_SCHEMA
    assert payload["inventory_policy"]["selection_performed"] is False
    assert payload["inventories"]["dev"]["split"] == "dev"
    assert payload["inventories"]["dev"]["study_split"] == "candidate_validation"
    assert payload["inventories"]["train"]["split"] == "train"
    assert payload["inventories"]["train"]["study_split"] == "training"
    assert payload["counts"]["train"][availability.BUCKETS[0]]["eligible"] == 11
    assert all(
        item["audit_only_eligible_candidate"] is True
        for split in payload["inventories"].values()
        for item in split["eligible_candidates"]
    )
    dev_rows = payload["inventories"]["dev"]["eligible_candidates"]
    for bucket in availability.BUCKETS:
        bucket_rows = [item for item in dev_rows if item["prefix_bucket"] == bucket]
        assert bucket_rows == sorted(
            bucket_rows,
            key=lambda item: (
                availability.STRATA.index(
                    item["granite_prefix_quantile_stratum"]
                ),
                item["prospective_candidate_order_sha256"],
                item["id"],
            ),
        )
    train_rows = payload["inventories"]["train"]["eligible_candidates"]
    for bucket in availability.BUCKETS:
        bucket_rows = [item for item in train_rows if item["prefix_bucket"] == bucket]
        assert bucket_rows == sorted(
            bucket_rows,
            key=lambda item: (
                item["prospective_candidate_order_sha256"], item["id"]
            ),
        )
        assert all("prospective_training_order_sha256" in item for item in bucket_rows)
    assert not any(key.startswith("selected") for key in payload)
    assert payload["data_selected"] is False
    assert payload["tensor_values_read"] is False
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    assert payload["payload_sha256"] == availability.canonical(body)


def test_unknown_article_identity_field_fails_closed() -> None:
    with pytest.raises(availability.AuditError, match="unknown article identity field"):
        availability.identities({"mystery_article": article(1)})


def test_unknown_eligible_inventory_schema_fails_closed() -> None:
    with pytest.raises(availability.AuditError, match="unknown eligible-inventory"):
        availability.identities(
            {
                "schema": "unreviewed-availability/v1",
                "eligible_candidates": [
                    {"id": "hidden", "article_sha256": article(1)}
                ],
            }
        )


def test_measurement_values_do_not_change_extracted_exposure_identities() -> None:
    left = {
        "row": {
            "id": "historical-case",
            "article_sha256": article(7),
            "prefix_bucket": availability.BUCKETS[0],
            "mapped_kl": 0.01,
        }
    }
    right = json.loads(json.dumps(left))
    right["row"]["mapped_kl"] = 999.0
    assert availability.identities(left) == availability.identities(right)


def test_outcome_change_preserves_eligibility_and_order() -> None:
    left = {
        "row": {
            "id": "historical-case",
            "article_sha256": article(999),
            "prefix_bucket": availability.BUCKETS[0],
            "mapped_kl": 0.01,
        }
    }
    right = json.loads(json.dumps(left))
    right["row"]["mapped_kl"] = 999.0
    left_articles, left_cases = availability.identities(left)
    right_articles, right_cases = availability.identities(right)
    left_inventory = availability.freeze_inventory(
        universe(), exposed_articles=left_articles, exposed_cases=left_cases
    )
    right_inventory = availability.freeze_inventory(
        universe(), exposed_articles=right_articles, exposed_cases=right_cases
    )
    assert left_inventory == right_inventory


def test_duplicate_case_or_article_within_split_bucket_is_rejected() -> None:
    candidates = universe()
    duplicate = dict(candidates["dev"][availability.BUCKETS[0]][0])
    duplicate["id"] = "different-case-same-article"
    candidates["dev"][availability.BUCKETS[0]].append(duplicate)
    with pytest.raises(availability.AuditError, match="duplicate case/article"):
        availability.freeze_inventory(
            candidates, exposed_articles=set(), exposed_cases=set()
        )


def test_same_corpus_article_may_appear_in_both_prefix_bucket_inventories() -> None:
    candidates = universe()
    source = candidates["dev"][availability.BUCKETS[0]][0]
    cross_bucket = dict(source)
    cross_bucket["prefix_bucket"] = availability.BUCKETS[1]
    candidates["dev"][availability.BUCKETS[1]].append(cross_bucket)
    inventories, _ = availability.freeze_inventory(
        candidates, exposed_articles=set(), exposed_cases=set()
    )
    assert inventories["dev"]["cross_bucket_case_overlap"] == 1
    assert inventories["dev"]["cross_bucket_article_overlap"] == 1


def test_dev_train_case_or_article_overlap_is_rejected() -> None:
    candidates = universe()
    candidates["train"][availability.BUCKETS[0]][0]["article_sha256"] = candidates[
        "dev"
    ][availability.BUCKETS[0]][0]["article_sha256"]
    with pytest.raises(availability.AuditError, match="DEV and TRAIN"):
        availability.freeze_inventory(
            candidates, exposed_articles=set(), exposed_cases=set()
        )


def test_split_or_study_split_mix_is_rejected() -> None:
    candidates = universe()
    candidates["dev"][availability.BUCKETS[0]][0]["split"] = "train"
    with pytest.raises(availability.AuditError, match="candidate schema"):
        availability.freeze_inventory(
            candidates, exposed_articles=set(), exposed_cases=set()
        )
    candidates = universe()
    candidates["train"][availability.BUCKETS[1]][0]["study_split"] = (
        "candidate_validation"
    )
    with pytest.raises(availability.AuditError, match="candidate schema"):
        availability.freeze_inventory(
            candidates, exposed_articles=set(), exposed_cases=set()
        )


def test_audit_snapshot_candidates_are_not_exposures(tmp_path: Path) -> None:
    snapshot = audit_snapshot()
    path = tmp_path / "availability-audit-v1.json"
    raw = json.dumps(snapshot).encode()
    path.write_bytes(raw)
    articles, cases, audit_only = availability.identities_from_raw(path, raw)
    assert articles == set()
    assert cases == set()
    assert audit_only is True


@pytest.mark.parametrize(
    "mutation", ["selected", "candidate_selected", "missing_flag", "bad_digest"]
)
def test_matching_schema_alone_cannot_bypass_exposure_closure(
    mutation: str, tmp_path: Path
) -> None:
    snapshot = audit_snapshot()
    if mutation == "selected":
        snapshot["selection_performed"] = True
    elif mutation == "candidate_selected":
        snapshot["inventories"]["dev"]["eligible_candidates"][0]["selected"] = True
    elif mutation == "missing_flag":
        del snapshot["tensor_values_read"]
    else:
        snapshot["payload_sha256"] = "0" * 64
    if mutation != "bad_digest":
        snapshot["payload_sha256"] = availability.canonical(
            {key: value for key, value in snapshot.items() if key != "payload_sha256"}
        )
    path = tmp_path / "hostile-audit.json"
    raw = json.dumps(snapshot).encode()
    path.write_bytes(raw)
    with pytest.raises(availability.AuditError, match="malformed or selected"):
        availability.identities_from_raw(path, raw)


def test_nested_matching_schema_is_not_ignored(tmp_path: Path) -> None:
    nested = {"wrapper": audit_snapshot()}
    path = tmp_path / "nested.json"
    raw = json.dumps(nested).encode()
    path.write_bytes(raw)
    with pytest.raises(availability.AuditError, match="unknown eligible-inventory"):
        availability.identities_from_raw(path, raw)


def test_exposure_inventory_keeps_audit_snapshot_out_of_closure(tmp_path: Path) -> None:
    historical = tmp_path / "historical.json"
    historical.write_text(
        json.dumps(
            {
                "case": {
                    "id": "exposed-case",
                    "article_sha256": article(1),
                    "prefix_bucket": availability.BUCKETS[0],
                }
            }
        )
    )
    snapshot = tmp_path / "audit.json"
    snapshot.write_text(json.dumps(audit_snapshot()))
    articles, cases, inputs, ignored = availability.exposure_inventory(
        results_root=tmp_path
    )
    assert articles == {article(1)}
    assert cases == {"exposed-case"}
    assert len(inputs) == 1
    assert len(ignored) == 1
    assert ignored[0]["parse_status"] == "audit_only_not_exposure"


def test_symlinked_exposure_metadata_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text(json.dumps({"article_sha256": article(1)}))
    (tmp_path / "linked.json").symlink_to(target)
    with pytest.raises(availability.AuditError, match="symlink exposure metadata"):
        availability.exposure_inventory(results_root=tmp_path)


def test_tampered_prospective_inputs_rejected(tmp_path: Path) -> None:
    tampered = tmp_path / "prospective-inputs-v1.json"
    value = json.loads(availability.INPUTS.read_text())
    value["selection"]["selection_seed"] += 1
    tampered.write_text(json.dumps(value))
    with pytest.raises(availability.AuditError, match="prospective inputs changed"):
        availability.validate_inputs(inputs_path=tampered)


def test_run_executes_audit_only_and_honors_one_shot_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "availability.json"
    failure = tmp_path / "failure.json"
    monkeypatch.setattr(availability, "validate_inputs", lambda: validated())
    monkeypatch.setattr(
        availability,
        "exposure_inventory",
        lambda: (
            {article(999)},
            {"historical-case"},
            [{"path": "/history", "bytes": 1, "sha256": "f" * 64}],
            [],
        ),
    )
    monkeypatch.setattr(
        availability,
        "enumerate_candidates",
        lambda _: (universe(), {"offline_tokenizers": True}),
    )
    payload = availability.run(output=output, failure=failure)
    assert output.is_file() and not failure.exists()
    assert json.loads(output.read_text()) == payload
    assert payload["inventory_policy"]["selection_performed"] is False
    with pytest.raises(availability.AuditError, match="one-shot"):
        availability.run(output=output, failure=failure)
    assert not failure.exists()


def test_failure_artifact_is_exclusive_and_records_no_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "availability.json"
    failure = tmp_path / "failure.json"
    monkeypatch.setattr(availability, "validate_inputs", lambda: validated())
    monkeypatch.setattr(
        availability,
        "exposure_inventory",
        lambda: (_ for _ in ()).throw(availability.AuditError("hostile exposure")),
    )
    with pytest.raises(availability.AuditError, match="hostile exposure"):
        availability.run(output=output, failure=failure)
    receipt = json.loads(failure.read_text())
    assert not output.exists()
    assert receipt["schema"] == availability.FAILURE_SCHEMA
    assert receipt["selection_performed"] is False
    assert receipt["tensor_values_read"] is False
    assert receipt["model_forward_performed"] is False
    assert receipt["gpu_used"] is False


def test_exposure_drift_after_enumeration_aborts_before_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "availability.json"
    failure = tmp_path / "failure.json"
    snapshots = iter(
        [
            (
                {article(999)},
                {"historical-case"},
                [{"path": "/history", "bytes": 1, "sha256": "f" * 64}],
                [],
            ),
            (
                {article(999), article(1000)},
                {"historical-case", "new-case"},
                [{"path": "/history", "bytes": 2, "sha256": "e" * 64}],
                [],
            ),
        ]
    )
    monkeypatch.setattr(availability, "validate_inputs", lambda: validated())
    monkeypatch.setattr(availability, "exposure_inventory", lambda: next(snapshots))
    monkeypatch.setattr(
        availability,
        "enumerate_candidates",
        lambda _: (universe(), {"offline_tokenizers": True}),
    )
    with pytest.raises(availability.AuditError, match="closure changed"):
        availability.run(output=output, failure=failure)
    assert not output.exists()
    receipt = json.loads(failure.read_text())
    assert receipt["selection_performed"] is False


def test_atomic_publication_never_overwrites_existing_destination(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "receipt.json"
    destination.write_text("preserve-me")
    with pytest.raises(FileExistsError):
        availability._exclusive_json(destination, {"new": True})
    assert destination.read_text() == "preserve-me"
    assert list(tmp_path.glob(".receipt.json.tmp-*")) == []


def test_concurrent_publication_has_exactly_one_winner(tmp_path: Path) -> None:
    destination = tmp_path / "receipt.json"

    def publish(number: int) -> str:
        try:
            availability._exclusive_json(destination, {"number": number})
            return "published"
        except FileExistsError:
            return "exists"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(publish, (1, 2)))
    assert sorted(outcomes) == ["exists", "published"]
    assert json.loads(destination.read_text())["number"] in {1, 2}
    assert list(tmp_path.glob(".receipt.json.tmp-*")) == []


def test_mid_write_output_failure_cleans_temp_and_publishes_failure_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "availability.json"
    failure = tmp_path / "failure.json"
    monkeypatch.setattr(availability, "validate_inputs", lambda: validated())
    monkeypatch.setattr(
        availability,
        "exposure_inventory",
        lambda: (
            {article(999)},
            {"historical-case"},
            [{"path": "/history", "bytes": 1, "sha256": "f" * 64}],
            [],
        ),
    )
    monkeypatch.setattr(
        availability,
        "enumerate_candidates",
        lambda _: (universe(), {"offline_tokenizers": True}),
    )
    real_write_all = availability._write_all
    calls = 0

    def fail_first_write(descriptor: int, raw: bytes) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert descriptor >= 0 and raw
            raise OSError("injected mid-write failure")
        real_write_all(descriptor, raw)

    monkeypatch.setattr(availability, "_write_all", fail_first_write)
    with pytest.raises(OSError, match="injected mid-write"):
        availability.run(output=output, failure=failure)
    assert not output.exists()
    assert failure.is_file()
    assert json.loads(failure.read_text())["selection_performed"] is False
    assert list(tmp_path.glob(".*.tmp-*")) == []


def test_file_pins_are_stable() -> None:
    assert hashlib.sha256(availability.PLAN.read_bytes()).hexdigest() == availability.PLAN_SHA256
    assert hashlib.sha256(availability.INPUTS.read_bytes()).hexdigest() == availability.INPUTS_SHA256
    assert hashlib.sha256(availability.PLAN_REVIEW.read_bytes()).hexdigest() == availability.REVIEW_SHA256
    assert availability.IDENTITY_CLARIFICATION.stat().st_size == availability.IDENTITY_CLARIFICATION_BYTES
    assert (
        hashlib.sha256(availability.IDENTITY_CLARIFICATION.read_bytes()).hexdigest()
        == availability.IDENTITY_CLARIFICATION_SHA256
    )
