from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import pytest

import prepare_diagnostic as subject


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent


def actual_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        source_cases=CAMPAIGN / "layer-correspondence-audit-v1/cases-v1.json",
        source_plan=HERE / "source-availability-plan-v1.json",
        source_availability=HERE / "source-availability-v1.json",
        source_availability_acceptance=HERE
        / "source-availability-independent-acceptance-v1.json",
        proposal=HERE / "PROPOSAL.md",
        proposal_review=HERE / "proposal-independent-review-v1.json",
        rendering=CAMPAIGN / "layer-correspondence-audit-v1/mesh_rendering.py",
        granite_tokenizer=Path("/private/tmp/native-roster-tokenizers/granite"),
        output=tmp_path / "cases-v1.json",
    )


@pytest.fixture(scope="module")
def actual_payload(tmp_path_factory: pytest.TempPathFactory) -> dict:
    directory = tmp_path_factory.mktemp("actual-qg-layer-cases")
    payload = subject.prepare(actual_args(directory))
    assert json.loads((directory / "cases-v1.json").read_text()) == payload
    return payload


def test_actual_reviewed_inputs_prepare_v2_compatible_envelope(
    actual_payload: dict,
) -> None:
    assert actual_payload["schema"] == subject.SCHEMA
    assert set(actual_payload["edges"]) == {subject.EDGE}
    edge = actual_payload["edges"][subject.EDGE]
    assert edge["dimensions"] == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
    }
    assert edge["fixed_source_layer_map"] == [round(i * 35 / 39) for i in range(40)]
    assert len(edge["cases"]) == 128
    assert [
        sum(row["audit_split"] == split for row in edge["cases"])
        for split in subject.EXPECTED_SPLITS
    ] == [32, 32, 64]
    assert len({row["case_id"] for row in edge["cases"]}) == 128
    assert len({row["article_sha256"] for row in edge["cases"]}) == 128
    assert all(len(row["cka_positions"]) == 128 for row in edge["cases"])
    assert all(
        row["probe_positions"]
        == [row["cka_positions"][index] for index in subject.PROBES]
        for row in edge["cases"]
    )
    assert all(row["raw_case"]["study_split"] == "training" for row in edge["cases"])
    assert all(
        row["source_current_stat"]["current_sha256_verified"] is False
        for row in edge["cases"]
    )
    assert actual_payload["limitations"] == {
        "articles": "previously_exposed_train",
        "outer_role": "probe_internal_only",
        "fresh_quality_cohort": False,
        "historical_content_reverified": False,
        "current_sha256_verified": False,
        "new_cohort_selected": False,
        "new_tensor_files": 0,
    }
    assert all(actual_payload[key] is False for key in subject.FLAGS)


def test_positions_are_deterministic_and_reject_insufficient_geometry() -> None:
    geometry = {
        "regions": [{"token_pieces": [{"token": index} for index in range(256)]}]
    }
    assert subject.positions(geometry) == list(range(1, 256, 2))
    with pytest.raises(subject.PreparationError, match="too few"):
        subject.positions(
            {"regions": [{"token_pieces": [{"token": index} for index in range(127)]}]}
        )


def test_actual_preparation_never_opens_historical_tensor_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = subject.os.open
    opened: list[str] = []

    def guarded(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        opened.append(str(path))
        if str(path).endswith(".pt"):
            raise AssertionError("historical tensor opened during CPU preparation")
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(subject.os, "open", guarded)
    subject.prepare(actual_args(tmp_path))
    assert opened
    assert not any(path.endswith(".pt") for path in opened)


def test_case_order_and_current_stat_drift_fail_before_rendering() -> None:
    source = json.loads(
        (CAMPAIGN / "layer-correspondence-audit-v1/cases-v1.json").read_text()
    )
    plan = json.loads((HERE / "source-availability-plan-v1.json").read_text())
    availability = json.loads((HERE / "source-availability-v1.json").read_text())
    (
        source["edges"]["qwen3_to_phi3"]["cases"][0],
        source["edges"]["qwen3_to_phi3"]["cases"][1],
    ) = (
        source["edges"]["qwen3_to_phi3"]["cases"][1],
        source["edges"]["qwen3_to_phi3"]["cases"][0],
    )
    with pytest.raises(subject.PreparationError, match="order"):
        subject.prepare_payload(
            source=source,
            plan=plan,
            availability=availability,
            current_stats=availability["path_stat_identities"],
            proposal_binding={},
            review_binding={},
            plan_binding={},
            availability_binding={},
            availability_acceptance_binding={},
            rendering_binding={},
            rendering=object(),
            tokenizer=object(),
            tokenizer_bindings={},
        )

    source = json.loads(
        (CAMPAIGN / "layer-correspondence-audit-v1/cases-v1.json").read_text()
    )
    stats = copy.deepcopy(availability["path_stat_identities"])
    stats[0]["case_id"] = "detached"
    with pytest.raises(subject.PreparationError, match="lineage"):
        subject.prepare_payload(
            source=source,
            plan=plan,
            availability=availability,
            current_stats=stats,
            proposal_binding={},
            review_binding={},
            plan_binding={},
            availability_binding={},
            availability_acceptance_binding={},
            rendering_binding={},
            rendering=object(),
            tokenizer=object(),
            tokenizer_bindings={},
        )


def test_review_availability_and_rendering_binding_drift_reject(
    tmp_path: Path,
) -> None:
    args = actual_args(tmp_path)
    altered_source = tmp_path / "altered-cases.json"
    altered_source.write_bytes(args.source_cases.read_bytes() + b"\n")
    args.source_cases = altered_source
    with pytest.raises(subject.PreparationError, match="accepted source cases changed"):
        subject.prepare(
            args,
            tokenizer_factory=lambda _path: pytest.fail(
                "tokenizer must not load before source binding validation"
            ),
        )

    args = actual_args(tmp_path)
    review = json.loads(args.proposal_review.read_text())
    review["bindings"]["PROPOSAL.md"]["sha256"] = "0" * 64
    bad_review = tmp_path / "bad-review.json"
    bad_review.write_text(json.dumps(review))
    args.proposal_review = bad_review
    with pytest.raises(subject.PreparationError, match="reviewed proposal"):
        subject.prepare(args)

    args = actual_args(tmp_path)
    acceptance = json.loads(args.source_availability_acceptance.read_text())
    acceptance["tensor_bytes_read"] = 1
    bad_acceptance = tmp_path / "bad-acceptance.json"
    bad_acceptance.write_text(json.dumps(acceptance))
    args.source_availability_acceptance = bad_acceptance
    with pytest.raises(subject.PreparationError, match="availability acceptance"):
        subject.prepare(args)

    args = actual_args(tmp_path)
    bad_rendering = tmp_path / "mesh_rendering.py"
    bad_rendering.write_bytes(args.rendering.read_bytes() + b"\n")
    args.rendering = bad_rendering
    with pytest.raises(subject.PreparationError, match="rendering implementation"):
        subject.prepare(args)


def test_exclusive_publication_preserves_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "output.json"
    subject.write_exclusive(output, {"value": 1})
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        subject.write_exclusive(output, {"value": 2})
    assert output.read_bytes() == original


def test_exclusive_publication_does_not_unlink_competing_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "output.json"
    competitor = tmp_path / "competitor.json"
    competitor.write_bytes(b"competitor\n")
    original_write = subject.os.write
    replaced = False

    def replace_then_fail(descriptor: int, value: Any) -> int:
        nonlocal replaced
        if not replaced:
            replaced = True
            competitor.replace(output)
            raise OSError("injected write failure")
        return original_write(descriptor, value)

    monkeypatch.setattr(subject.os, "write", replace_then_fail)
    with pytest.raises(OSError, match="injected write failure"):
        subject.write_exclusive(output, {"value": 1})
    assert output.read_bytes() == b"competitor\n"
