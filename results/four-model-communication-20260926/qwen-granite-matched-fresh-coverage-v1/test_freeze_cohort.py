from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent


def load(name: str, filename: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


freeze = load("matched_fresh_freezer", "freeze_cohort.py")
auditor = load("matched_fresh_auditor_for_freezer", "prepare_availability.py")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def binding(path: Path) -> dict[str, Any]:
    return freeze.read_regular(path)[1]


def candidates() -> dict[str, dict[str, list[dict[str, Any]]]]:
    result: dict[str, dict[str, list[dict[str, Any]]]] = {
        split: {bucket: [] for bucket in auditor.BUCKETS} for split in auditor.SPLITS
    }
    for split in auditor.SPLITS:
        total = 48 if split == "dev" else 500
        for bucket_number, bucket in enumerate(auditor.BUCKETS):
            for number in range(total):
                case_id = f"{split}-{bucket_number}-{number:04d}"
                result[split][bucket].append(
                    {
                        "id": case_id,
                        "article_sha256": auditor.canonical(case_id),
                        "split": split,
                        "study_split": auditor.SPLITS[split],
                        "prefix_bucket": bucket,
                        "granite_prefix_quantile_stratum": auditor.STRATA[number % 4],
                        "render_checks": {
                            "qwen3": {"prefix_tokens": 250 + number % 400}
                        },
                    }
                )
    return result


@pytest.fixture(scope="module")
def audited_inputs() -> dict[str, Any]:
    return auditor.validate_inputs()


def make_contract(tmp_path: Path, audited_inputs: dict[str, Any]) -> dict[str, Any]:
    exposure_articles = {"e" * 64}
    exposure_cases = {"old-case"}
    exposure_inputs = [
        {
            "path": str(tmp_path / "recorded-exposure.json"),
            "bytes": 7,
            "sha256": "f" * 64,
            "article_count": 1,
            "case_count": 1,
        }
    ]
    audit = auditor.build_payload(
        audited_inputs,
        candidates(),
        exposed_articles=exposure_articles,
        exposed_cases=exposure_cases,
        exposure_inputs=exposure_inputs,
        audit_only_inputs=[],
        dependency_receipt={"offline_tokenizers": True, "outcome_values_used": False},
    )
    audit_path = tmp_path / "availability-audit-v1.json"
    acceptance_path = tmp_path / "availability-audit-independent-acceptance-v1.json"
    review_path = tmp_path / "freezer-code-review-v1.json"
    write_json(audit_path, audit)
    acceptance = {
        "schema": (
            "qwen-granite-matched-fresh-coverage-availability-audit-"
            "independent-acceptance/v1"
        ),
        "verdict": "ACCEPT_FROZEN_ELIGIBILITY_INVENTORIES",
        "approved": True,
        "reviewed_by": "independent_test_reviewer",
        "audit": binding(audit_path),
        "auditor": binding(freeze.AUDITOR),
        "auditor_tests": binding(freeze.AUDITOR_TESTS),
        "auditor_code_review": binding(freeze.AUDITOR_REVIEW),
        "clarification": binding(freeze.CLARIFICATION),
        "scope": "Metadata availability only; no cases selected or models executed.",
        **freeze.FLAGS,
    }
    write_json(acceptance_path, acceptance)
    file_paths = {
        "freeze_cohort.py": freeze.FREEZER,
        "test_freeze_cohort.py": freeze.FREEZER_TESTS,
        "select_frozen_cohort.py": freeze.SELECTOR,
        "test_select_frozen_cohort.py": freeze.SELECTOR_TESTS,
        "availability-audit-v1.json": audit_path,
        "availability-audit-independent-acceptance-v1.json": acceptance_path,
        "prepare_availability.py": freeze.BASE_AUDITOR,
        "test_prepare_availability.py": freeze.BASE_AUDITOR_TESTS,
        "availability-code-review-v1.json": freeze.BASE_AUDITOR_REVIEW,
        "prepare_availability_count_contract.py": freeze.AUDITOR,
        "test_prepare_availability_count_contract.py": freeze.AUDITOR_TESTS,
        "COUNT-CONTRACT-AMENDMENT.md": freeze.AMENDMENT,
        "count-contract-code-review-v1.json": freeze.AUDITOR_REVIEW,
        "count-contract-retry-protocol-v1.json": freeze.RETRY_PROTOCOL,
        "availability-audit-failure-v1.json": freeze.ORIGINAL_AUDIT_FAILURE,
        "grouped-case-id-provenance-1.json": (
            freeze.HERE.parent
            / "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/comparison-v1.json"
        ),
        "grouped-case-id-provenance-2.json": (
            freeze.HERE.parent
            / (
                "natural-objective-ablation-pilot-v1/descriptive-evaluation-v1/"
                "descriptive-comparison-v1.json"
            )
        ),
        "IDENTITY-EXTRACTION-CLARIFICATION.md": freeze.CLARIFICATION,
        "PLAN.md": freeze.PLAN,
        "prospective-inputs-v1.json": freeze.INPUTS,
        "prospective-plan-review-v1.json": freeze.PLAN_REVIEW,
    }
    review = {
        "schema": "qwen-granite-matched-fresh-coverage-cohort-freezer-code-review/v1",
        "verdict": "APPROVE_DETERMINISTIC_COHORT_FREEZER",
        "approved": True,
        "reviewed_by": "independent_test_reviewer",
        "files": {name: binding(path) for name, path in file_paths.items()},
        **freeze.FLAGS,
    }
    write_json(review_path, review)
    audit_only = [{**binding(audit_path), "parse_status": "audit_only_not_exposure"}]
    exposure = (exposure_articles, exposure_cases, exposure_inputs, audit_only)
    paths = {
        "audit": audit_path,
        "availability-audit-v1.json": audit_path,
        "availability-audit-independent-acceptance-v1.json": acceptance_path,
        "freezer-code-review-v1.json": review_path,
    }
    return {
        "paths": paths,
        "exposure": exposure,
        "audit_path": audit_path,
        "acceptance_path": acceptance_path,
        "review_path": review_path,
    }


def validated_contract(tmp_path: Path, audited_inputs: dict[str, Any]) -> dict[str, Any]:
    contract = make_contract(tmp_path, audited_inputs)
    return freeze.validate_prerequisites(
        paths=contract["paths"], current_exposure=contract["exposure"]
    )


def test_real_audit_acceptance_review_and_selector_produce_capture_manifest(
    tmp_path: Path, audited_inputs: dict[str, Any]
) -> None:
    validated = validated_contract(tmp_path, audited_inputs)
    payload = freeze.finalize(validated)
    assert payload["schema"] == "qwen-granite-matched-fresh-coverage-cases/v1"
    assert len(payload["validation_cases"]) == len(payload["validation_ids"]) == 64
    assert len(payload["training_cases"]) == len(payload["training_ids"]) == 960
    assert len(payload["training_order"]) == 960
    assert payload["training_order_sha256"] == freeze.canonical(payload["training_order"])
    assert len(payload["wrong_source_evidence"]) == len(payload["wrong_source_ids"]) == 64
    assert payload["source_prefix_tokens_total"] == sum(
        row["render_checks"]["qwen3"]["prefix_tokens"]
        for row in payload["validation_cases"] + payload["training_cases"]
    )
    storage = payload["storage_projection"]
    assert storage["source_capture_raw_bytes"] == (
        payload["source_prefix_tokens_total"] * 36 * 2048 * 4
    )
    assert storage["serialized_tensor_bytes_upper_bound"] >= 138_471_398_138
    assert storage["disk_reserve_bytes"] == 30 << 30
    assert storage["minimum_free_bytes"] == (
        storage["serialized_tensor_bytes_upper_bound"] + (30 << 30)
    )
    assert payload["payload_sha256"] == freeze.canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    assert payload["tensor_values_read"] is False
    assert all(payload[key] is False for key in freeze.FLAGS)


@pytest.mark.parametrize("artifact", ["acceptance", "freezer_review", "lineage"])
def test_tampered_review_or_lineage_fails_closed(
    tmp_path: Path, audited_inputs: dict[str, Any], artifact: str
) -> None:
    contract = make_contract(tmp_path, audited_inputs)
    if artifact == "acceptance":
        path = contract["acceptance_path"]
        value = json.loads(path.read_text())
        value["approved"] = False
    elif artifact == "freezer_review":
        path = contract["review_path"]
        value = json.loads(path.read_text())
        value["files"]["select_frozen_cohort.py"]["sha256"] = "0" * 64
    else:
        path = contract["audit_path"]
        value = json.loads(path.read_text())
        value["accepted_lineage_sha256"] = "0" * 64
        body = {key: item for key, item in value.items() if key != "payload_sha256"}
        value["payload_sha256"] = auditor.canonical(body)
    write_json(path, value)
    with pytest.raises(freeze.FreezeError):
        freeze.validate_prerequisites(
            paths=contract["paths"], current_exposure=contract["exposure"]
        )


def test_exposure_union_or_snapshot_change_fails_closed(
    tmp_path: Path, audited_inputs: dict[str, Any]
) -> None:
    contract = make_contract(tmp_path, audited_inputs)
    articles, cases, inputs, audit_only = contract["exposure"]
    with pytest.raises(freeze.FreezeError, match="exposure closure"):
        freeze.validate_prerequisites(
            paths=contract["paths"],
            current_exposure=(articles | {"a" * 64}, cases, inputs, audit_only),
        )


def test_invalid_source_token_proof_fails_without_fallback(
    tmp_path: Path, audited_inputs: dict[str, Any]
) -> None:
    validated = validated_contract(tmp_path, audited_inputs)
    reviewed_selector = validated["selector"]

    class InvalidProofSelector:
        @staticmethod
        def select(*args: Any, **kwargs: Any) -> dict[str, Any]:
            selected = reviewed_selector.select(*args, **kwargs)
            selected["validation_cases"][0]["render_checks"]["qwen3"][
                "prefix_tokens"
            ] = 0
            return selected

    validated["selector"] = InvalidProofSelector
    with pytest.raises(freeze.FreezeError, match="source-token proof"):
        freeze.finalize(validated)


def test_atomic_publication_is_exclusive_and_cleans_temporary_files(tmp_path: Path) -> None:
    output = tmp_path / "cases-v1.json"
    freeze._publish(output, {"value": 1})
    with pytest.raises(FileExistsError):
        freeze._publish(output, {"value": 2})
    assert json.loads(output.read_text()) == {"value": 1}
    assert list(tmp_path.glob(".cases-v1.json.tmp-*")) == []


def test_concurrent_publication_has_exactly_one_winner(tmp_path: Path) -> None:
    output = tmp_path / "cases-v1.json"

    def publish(value: int) -> bool:
        try:
            freeze._publish(output, {"value": value})
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(publish, (1, 2)))
    assert sorted(results) == [False, True]
    assert json.loads(output.read_text())["value"] in {1, 2}
    assert list(tmp_path.glob(".cases-v1.json.tmp-*")) == []


def test_midwrite_failure_leaves_no_destination_or_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "cases-v1.json"

    def fail_write(_descriptor: int, _raw: bytes) -> None:
        raise OSError("injected write failure")

    monkeypatch.setattr(freeze, "_write_all", fail_write)
    with pytest.raises(OSError, match="injected"):
        freeze._publish(output, {"value": 1})
    assert not output.exists()
    assert list(tmp_path.glob(".cases-v1.json.tmp-*")) == []


class ExposureProbe:
    def __init__(self, snapshots: list[Any]) -> None:
        self.snapshots = snapshots

    def exposure_inventory(self) -> Any:
        return self.snapshots.pop(0)

    @staticmethod
    def exposure_snapshots_equal(left: Any, right: Any) -> bool:
        return left == right


def test_run_rechecks_exposure_after_selection_and_publishes_failure_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = ({"a"}, {"c"}, [{"sha256": "1"}], [])
    after = ({"a", "b"}, {"c"}, [{"sha256": "2"}], [])
    validated = {"auditor": ExposureProbe([after]), "current_exposure": before}
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: validated)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"ready": True})
    output = tmp_path / "cases-v1.json"
    failure = tmp_path / "cohort-freeze-failure-v1.json"
    with pytest.raises(freeze.FreezeError, match="changed during"):
        freeze.run(output=output, failure=failure)
    assert not output.exists()
    receipt = json.loads(failure.read_text())
    assert receipt["selection_published"] is False
    assert receipt["tensor_values_read"] is False


def test_run_records_atomic_output_publication_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = ({"a"}, {"c"}, [{"sha256": "1"}], [])
    validated = {"auditor": ExposureProbe([snapshot]), "current_exposure": snapshot}
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: validated)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"ready": True})
    real_publish = freeze._publish
    calls = 0

    def fail_first(path: Path, value: dict[str, Any]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("injected final publication failure")
        real_publish(path, value)

    monkeypatch.setattr(freeze, "_publish", fail_first)
    output = tmp_path / "cases-v1.json"
    failure = tmp_path / "cohort-freeze-failure-v1.json"
    with pytest.raises(OSError, match="injected"):
        freeze.run(output=output, failure=failure)
    assert not output.exists()
    receipt = json.loads(failure.read_text())
    assert receipt["selection_published"] is False
    assert receipt["error_type"] == "OSError"


def test_read_regular_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(freeze.FreezeError, match="nonsymlink"):
        freeze.read_regular(link)


def test_binding_and_parse_share_one_snapshot_despite_later_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "input.json"
    path.write_text('{"value":"accepted"}\n')
    calls = 0
    original = freeze.read_regular

    def counted(candidate: Path) -> tuple[bytes, dict[str, Any]]:
        nonlocal calls
        calls += 1
        return original(candidate)

    monkeypatch.setattr(freeze, "read_regular", counted)
    snapshots = freeze.Snapshots()
    first = snapshots.get(path)
    accepted_binding = dict(first[1])
    path.write_text('{"value":"mutated"}\n')
    second = snapshots.get(path)
    parsed, parsed_binding = freeze.snapshot_json(second, path)
    assert calls == 1
    assert parsed == {"value": "accepted"}
    assert parsed_binding == accepted_binding
