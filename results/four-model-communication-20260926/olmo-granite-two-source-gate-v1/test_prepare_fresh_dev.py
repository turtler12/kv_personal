from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
PATH = HERE / "prepare_fresh_dev.py"
SPEC = importlib.util.spec_from_file_location("two_source_gate_prepare_tested", PATH)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def dump(path: Path, value: object) -> str:
    path.write_text(json.dumps(value, sort_keys=True))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reviewed(tmp_path: Path) -> tuple[Path, str]:
    inputs = json.loads(module.INPUTS.read_text())
    value = {
        "schema": module.REVIEW_SCHEMA,
        "verdict": module.REVIEW_VERDICT,
        "approved": True,
        "preparer": module.binding(PATH),
        "tests": module.binding(Path(__file__)),
        "plan": module.binding(module.PLAN),
        "prospective_inputs": module.binding(module.INPUTS),
        "prospective_plan_review": module.binding(module.PLAN_APPROVAL),
        "predecessor_preparer": module.binding(module.PREDECESSOR_PREPARER),
        "predecessor_tests": module.binding(module.PREDECESSOR_TESTS),
        "predecessor_review": module.binding(module.PREDECESSOR_REVIEW),
        "predecessor_candidate": module.binding(module.PREDECESSOR_CANDIDATE),
        "additional_quarantined_empty_metadata": module.additional_empty_bindings(),
        "accepted_evidence_bindings": module.observed_evidence_bindings(inputs),
        **module.FLAGS,
    }
    path = tmp_path / "review.json"
    return path, dump(path, value)


def candidate() -> dict[str, Any]:
    predecessor = json.loads(module.PREDECESSOR_CANDIDATE.read_text())
    predecessor["cases"] = predecessor["cases"][:64]
    return predecessor


def test_validate_only_binds_plan_predecessor_and_review(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    review, sha256 = reviewed(tmp_path)
    assert module.main(
        [
            "--preparer-review",
            str(review),
            "--preparer-review-sha256",
            sha256,
            "--validate-only",
        ]
    ) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["validated"] is True
    assert receipt["selection_performed"] is False
    assert receipt["tensor_values_read"] == 0
    assert receipt["preparation_receipt"]["plan"]["sha256"] == (
        module.binding(module.PLAN)["sha256"]
    )


def test_build_payload_adds_current_receipt_and_exposure_closure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Base:
        SELECTION_SEED = module.SELECTION_SEED

        @staticmethod
        def prepare(**_: object) -> dict[str, Any]:
            value = candidate()
            value["selection_seed"] = module.SELECTION_SEED
            value["recorded_exposed_articles"] = 3
            value["recorded_exposed_articles_sha256"] = "a" * 64
            value["exposure_manifest_inputs"] = [
                {"path": "/metadata/new-qtrain.json", "bytes": 5, "sha256": "b" * 64}
            ]
            return value

    validated = {
        "module": Base,
        "reviewed_selection_dependencies": {"sentinel": True},
        "additional_quarantined_empty_metadata": [],
        "accepted_articles": set(),
        "accepted_cases": set(),
        "receipt": {"plan": {"bytes": 1, "sha256": "c" * 64}},
    }
    monkeypatch.setattr(
        module,
        "exposure_inventory",
        lambda _base, _additional: (
            {"f" * 64},
            {"historical-case"},
            [
                {
                    "path": "/metadata/new-qtrain.json",
                    "bytes": 5,
                    "sha256": "b" * 64,
                }
            ],
        ),
    )
    payload = module.build_payload(validated)
    assert payload["schema"] == module.SCHEMA
    assert "calibration" not in payload
    assert payload["preparation_receipt"]["exposure_closure"][
        "includes_all_recorded_metadata_through_execution"
    ] is True
    assert payload["preparation_receipt"]["exposure_closure"]["inputs"][0][
        "path"
    ].endswith("new-qtrain.json")
    assert payload["selection_outcome_blind"] is True
    assert payload["model_forward_performed"] is False


def test_case_exposure_parser_includes_plural_and_nested_ids() -> None:
    value = {
        "training_case_ids": ["train-a", "train-b"],
        "training_ids": ["train-c"],
        "dev_ids": ["dev-d"],
        "validation_ids": ["validation-e"],
        "selected_ids": ["selected-f"],
        "ordered_case_ids": ["ordered-g"],
        "replay_case_ids": ["replay-h"],
        "nested": {"donor_case_id": "donor-c"},
        "cases": [{"id": "row-d", "article_sha256": "f" * 64}],
    }
    assert module._case_identities(value) == {
        "train-a",
        "train-b",
        "train-c",
        "dev-d",
        "validation-e",
        "selected-f",
        "ordered-g",
        "replay-h",
        "donor-c",
        "row-d",
    }


def test_actual_predecessor_exposure_parser_covers_plural_recent_articles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = module.read_regular(module.PREDECESSOR_PREPARER)
    predecessor = module._load_exact_module(module.PREDECESSOR_PREPARER, raw)
    recent = tmp_path / "new-qtrain.json"
    recent.write_text(
        json.dumps(
            {
                "training_article_sha256s": ["1" * 64],
                "article_identities": ["2" * 64],
                "nested": {"source_article_sha256": "3" * 64},
            }
        )
    )
    value = json.loads(recent.read_text())
    value["training_case_ids"] = ["new-train-case"]
    recent.write_text(json.dumps(value))
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(predecessor, "quarantined_legacy_bindings", lambda _: [])
    articles, cases, inputs = module.exposure_inventory(predecessor)
    assert {"1" * 64, "2" * 64, "3" * 64} <= articles
    assert "new-train-case" in cases
    assert len(inputs) == 1 and inputs[0]["article_count"] == 3


def test_unknown_empty_exposure_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = module.read_regular(module.PREDECESSOR_PREPARER)
    predecessor = module._load_exact_module(module.PREDECESSOR_PREPARER, raw)
    (tmp_path / "unknown.json").write_bytes(b"")
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(predecessor, "quarantined_legacy_bindings", lambda _: [])
    with pytest.raises(module.PreparationError, match="unreviewed empty"):
        module.exposure_inventory(predecessor)


def test_symlinked_relevant_exposure_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = module.read_regular(module.PREDECESSOR_PREPARER)
    predecessor = module._load_exact_module(module.PREDECESSOR_PREPARER, raw)
    target = tmp_path / "target.json"
    target.write_text('{"case_id":"historical"}')
    (tmp_path / "linked.json").symlink_to(target)
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(predecessor, "quarantined_legacy_bindings", lambda _: [])
    with pytest.raises(module.PreparationError, match="symlinked exposure"):
        module.exposure_inventory(predecessor)


def test_changed_reviewed_empty_exposure_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, _ = module.read_regular(module.PREDECESSOR_PREPARER)
    predecessor = module._load_exact_module(module.PREDECESSOR_PREPARER, raw)
    relative = predecessor.QUARANTINED_LEGACY_RELATIVE_PATHS[0]
    changed = tmp_path / relative
    changed.parent.mkdir(parents=True)
    changed.write_text("{}")
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    with pytest.raises(predecessor.PreparationError, match="quarantined legacy"):
        module.exposure_inventory(predecessor)


def test_atomic_replacement_during_read_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "evidence.json"
    replacement = tmp_path / "replacement.json"
    path.write_bytes(b"original")
    replacement.write_bytes(b"changed!")
    original_read = module.os.read
    replaced = False

    def replacing_read(descriptor: int, size: int) -> bytes:
        nonlocal replaced
        chunk = original_read(descriptor, size)
        if chunk and not replaced:
            replacement.replace(path)
            replaced = True
        return chunk

    monkeypatch.setattr(module.os, "read", replacing_read)
    with pytest.raises(module.PreparationError, match="changed during read"):
        module.read_regular(path)


@pytest.mark.parametrize("target", [module.PLAN_APPROVAL, module.PREDECESSOR_CANDIDATE])
def test_symlinked_reviewed_input_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: Path
) -> None:
    link = tmp_path / target.name
    link.symlink_to(target)
    review, sha256 = reviewed(tmp_path)
    attribute = "PLAN_APPROVAL" if target == module.PLAN_APPROVAL else "PREDECESSOR_CANDIDATE"
    monkeypatch.setattr(module, attribute, link)
    with pytest.raises(module.PreparationError, match="regular nonsymlink"):
        module.validate_inputs(review, sha256)


def test_mutated_predecessor_binding_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    review, sha256 = reviewed(tmp_path)
    changed = json.loads(module.PREDECESSOR_CANDIDATE.read_text())
    changed["selection_outcome_blind"] = False
    path = tmp_path / "candidate.json"
    dump(path, changed)
    monkeypatch.setattr(module, "PREDECESSOR_CANDIDATE", path)
    with pytest.raises(module.PreparationError, match="predecessor candidate"):
        module.validate_inputs(review, sha256)


def test_missing_accepted_cohort_identity_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Base:
        SELECTION_SEED = module.SELECTION_SEED

        @staticmethod
        def prepare(**_: object) -> dict[str, Any]:
            value = candidate()
            value["selection_seed"] = module.SELECTION_SEED
            value["recorded_exposed_articles"] = 1
            value["recorded_exposed_articles_sha256"] = "a" * 64
            value["exposure_manifest_inputs"] = []
            return value

    monkeypatch.setattr(
        module,
        "exposure_inventory",
        lambda *_: ({"a" * 64}, {"known-case"}, []),
    )
    with pytest.raises(module.PreparationError, match="accepted article cohort"):
        module.build_payload(
            {
                "module": Base,
                "reviewed_selection_dependencies": {},
                "additional_quarantined_empty_metadata": [],
                "accepted_articles": {"b" * 64},
                "accepted_cases": {"known-case"},
                "receipt": {},
            }
        )


def test_new_seed_order_and_donors_are_exact_and_article_disjoint() -> None:
    raw, _ = module.read_regular(module.PREDECESSOR_PREPARER)
    predecessor = module._load_exact_module(module.PREDECESSOR_PREPARER, raw)
    predecessor.SELECTION_SEED = module.SELECTION_SEED
    rows = [
        {
            "id": f"case-{bucket}-{index}",
            "article_sha256": f"{offset:064x}",
            "prefix_bucket": bucket,
        }
        for offset, (bucket, index) in enumerate(
            (
                (bucket, index)
                for bucket in ("approximately-256", "approximately-512")
                for index in range(32)
            ),
            1,
        )
    ]
    ordered = predecessor.deterministic_order(rows)
    expected = sorted(
        rows,
        key=lambda row: (
            hashlib.sha256(
                f"{module.SELECTION_SEED}:fresh-dev-order:{row['id']}".encode()
            ).hexdigest(),
            row["id"],
        ),
    )
    assert ordered == expected
    wrong, _ = predecessor.wrong_source(ordered)
    by_id = {row["id"]: row for row in ordered}
    assert set(wrong) == set(by_id)
    assert all(
        donor != case_id
        and by_id[donor]["article_sha256"] != by_id[case_id]["article_sha256"]
        and by_id[donor]["prefix_bucket"] == by_id[case_id]["prefix_bucket"]
        for case_id, donor in wrong.items()
    )


def test_write_once_is_exclusive_and_requires_canonical_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "data-v1/fresh-dev-cases-v1.json"
    monkeypatch.setattr(module, "OUTPUT", output)
    module.write_once(output, {"schema": module.SCHEMA})
    with pytest.raises(module.PreparationError, match="already exists"):
        module.write_once(output, {"schema": module.SCHEMA})
    with pytest.raises(module.PreparationError, match="output must be exactly"):
        module.write_once(tmp_path / "other.json", {"schema": module.SCHEMA})
