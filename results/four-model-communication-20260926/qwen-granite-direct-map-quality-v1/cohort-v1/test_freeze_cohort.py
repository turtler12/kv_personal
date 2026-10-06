from __future__ import annotations

import importlib.util
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "freeze_cohort.py"
BASE_TESTS = (
    HERE.parents[1]
    / "qwen-granite-cache-supervision-v1/cohort-v1/test_select_frozen_cohort.py"
)


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module():
    return load(DRIVER, "direct_map_freezer_test")


def write_reviews(freezer, tmp_path: Path) -> dict[str, Path]:
    selector_review = tmp_path / "selector-review.json"
    freezer_review = tmp_path / "freezer-review.json"
    overrides = {
        "selector-code-review-v1.json": selector_review,
        "freezer-code-review-v1.json": freezer_review,
    }
    selector_files = {}
    for name in ("select_frozen_cohort.py", "test_select_frozen_cohort.py"):
        selector_files[name] = freezer.read_regular(freezer.configured_paths()[name])[1]
    selector_review.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-direct-map-quality-selector-code-review/v1",
                "verdict": "APPROVE_REUSED_OUTCOME_BLIND_DEV64_SELECTOR_WRAPPER",
                "approved": True,
                "reviewed_by": "test",
                "files": selector_files,
                **freezer.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    )
    bindings = freezer.review_bindings(overrides)
    bindings["selector-code-review-v1.json"] = freezer.read_regular(selector_review)[1]
    freezer_review.write_text(
        json.dumps(
            {
                "schema": "qwen-granite-direct-map-quality-cohort-freezer-code-review/v1",
                "verdict": "APPROVE_ONE_SHOT_DIRECT_MAP_DEV64_COHORT_FREEZER",
                "approved": True,
                "reviewed_by": "test",
                "files": bindings,
                **freezer.FLAGS,
            },
            sort_keys=True,
        )
        + "\n"
    )
    return overrides


def synthetic_current_exposure(freezer):
    audit = json.loads(freezer.AUDIT.read_bytes())
    closure = audit["exposure_closure"]
    audit_binding = freezer.read_regular(freezer.AUDIT)[1]
    acceptance_binding = freezer.read_regular(freezer.AUDIT_ACCEPTANCE)[1]
    audit_only = [
        {**binding, "parse_status": "audit_only_not_exposure"}
        for binding in (audit_binding, acceptance_binding)
    ]
    return (
        {f"{index:064x}" for index in range(closure["article_count"])},
        {f"case-{index}" for index in range(closure["case_count"])},
        closure["inputs"],
        audit_only,
    )


def test_actual_metadata_prerequisites_without_selection(tmp_path: Path) -> None:
    freezer = module()
    overrides = write_reviews(freezer, tmp_path)
    validated = freezer.validate_prerequisites(
        paths=overrides,
        current_exposure=synthetic_current_exposure(freezer),
    )
    assert len(validated["audit"]["inventory"]["eligible_candidates"]) == 3396
    assert validated["acceptance"]["eligible_rows"] == 3396
    assert (
        validated["dependency"]
        == validated["audit"]["dependency_receipt"][
            "current_runtime_dependency_closure"
        ]
    )


def test_review_drift_stops_before_code_compile(tmp_path: Path, monkeypatch) -> None:
    freezer = module()
    overrides = write_reviews(freezer, tmp_path)
    value = json.loads(overrides["selector-code-review-v1.json"].read_bytes())
    value["approved"] = False
    overrides["selector-code-review-v1.json"].write_text(json.dumps(value) + "\n")
    called = False

    def sentinel(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("unreviewed code compiled")

    monkeypatch.setattr(freezer, "_compile", sentinel)
    with pytest.raises(freezer.FreezeError, match="code review changed"):
        freezer.validate_prerequisites(
            paths=overrides,
            current_exposure=synthetic_current_exposure(freezer),
        )
    assert called is False


def test_pure_accepted_finalizer_is_reused_with_synthetic_inventory() -> None:
    freezer = module()
    selector = load(HERE / "select_frozen_cohort.py", "direct_map_selector_finalize")
    fixtures = load(BASE_TESTS, "direct_map_finalize_fixture")
    base_freezer = load(freezer.BASE_FREEZER, "direct_map_base_freezer_finalize")
    inventory = fixtures.inventory()
    for row in inventory["eligible_candidates"]:
        row["render_checks"]["qwen3"] = dict(row["render_checks"]["granite"])
    inventory = fixtures.rehash(inventory["eligible_candidates"])
    bindings = {
        name: {"path": f"/{name}", "bytes": 1, "sha256": "0" * 64}
        for name in freezer.configured_paths()
    }
    validated = {
        "audit": {"inventory": inventory},
        "exposure": (set(), set(), [], []),
        "selector": freezer._SelectorProxy(selector),
        "base_freezer": base_freezer,
        "bindings": bindings,
    }
    payload = freezer.finalize(validated)
    assert payload["schema"] == "qwen-granite-direct-map-quality-cases/v1"
    assert len(payload["validation_ids"]) == 64
    assert len(set(payload["validation_ids"])) == 64
    assert len({row["article_sha256"] for row in payload["validation_cases"]}) == 64
    assert payload["selection_seed_decision"] == bindings["selection-seeds-v1.json"]


def test_exposure_closure_rejects_changed_identity_counts() -> None:
    freezer = module()
    exposure = list(synthetic_current_exposure(freezer))
    exposure[0] = set(exposure[0]) | {"f" * 64}
    audit = json.loads(freezer.AUDIT.read_bytes())
    bindings = {
        "availability-audit-v2.json": freezer.read_regular(freezer.AUDIT)[1],
        "availability-independent-acceptance-v1.json": freezer.read_regular(
            freezer.AUDIT_ACCEPTANCE
        )[1],
    }
    with pytest.raises(freezer.FreezeError, match="exposure closure"):
        freezer._validate_exposure(audit, bindings, tuple(exposure))


def test_checked_publication_rejects_competitor(tmp_path: Path, monkeypatch) -> None:
    freezer = module()
    output = tmp_path / "cases.json"
    original_link = os.link

    def competing_link(source, destination):
        Path(destination).write_text("competitor\n")
        raise FileExistsError(destination)

    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(FileExistsError):
        freezer._publish(output, {"schema": "test/v1"})
    assert output.read_text() == "competitor\n"
    monkeypatch.setattr(os, "link", original_link)


@pytest.mark.parametrize("failure_point", ["directory_fsync", "published_read"])
def test_checked_publication_removes_owned_link_after_postlink_failure(
    tmp_path: Path, monkeypatch, failure_point: str
) -> None:
    freezer = module()
    output = tmp_path / "cases.json"
    original_fsync = os.fsync
    original_read = freezer.read_regular

    if failure_point == "directory_fsync":

        def failing_fsync(descriptor):
            mode = os.fstat(descriptor).st_mode
            if stat.S_ISDIR(mode):
                raise OSError("directory fsync failed")
            return original_fsync(descriptor)

        monkeypatch.setattr(os, "fsync", failing_fsync)
    else:

        def failing_read(path):
            if Path(path) == output:
                raise OSError("published read failed")
            return original_read(path)

        monkeypatch.setattr(freezer, "read_regular", failing_read)

    with pytest.raises(OSError, match="failed"):
        freezer._publish(output, {"schema": "test/v1"})
    assert not output.exists()


def test_claim_is_exclusive_and_parent_directory_is_fsynced(
    tmp_path: Path, monkeypatch
) -> None:
    freezer = module()
    claim = tmp_path / "data/claim.json"
    output = tmp_path / "data/cases.json"
    failure = tmp_path / "data/failure.json"
    original_open = os.open
    original_fsync = os.fsync
    directory_descriptors: set[int] = set()
    directory_fsyncs: list[int] = []

    def tracked_open(path, flags, *args):
        descriptor = original_open(path, flags, *args)
        if Path(path) == claim.parent:
            directory_descriptors.add(descriptor)
        return descriptor

    def tracked_fsync(descriptor):
        if descriptor in directory_descriptors:
            assert claim.exists()
            directory_fsyncs.append(descriptor)
        return original_fsync(descriptor)

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "fsync", tracked_fsync)
    freezer._acquire_claim(claim, output=output, failure=failure)
    assert len(directory_fsyncs) == 1
    with pytest.raises(freezer.FreezeError, match="claim already exists"):
        freezer._acquire_claim(claim, output=output, failure=failure)


def test_run_failure_is_explicit_and_does_not_publish_selection(
    tmp_path: Path, monkeypatch
) -> None:
    freezer = module()
    output = tmp_path / "data/cases.json"
    failure = tmp_path / "data/failure.json"
    claim = tmp_path / "data/claim.json"
    monkeypatch.setattr(
        freezer,
        "validate_prerequisites",
        lambda: (_ for _ in ()).throw(freezer.FreezeError("blocked")),
    )
    with pytest.raises(freezer.FreezeError, match="blocked"):
        freezer.run(output=output, failure=failure, claim=claim)
    assert not output.exists()
    receipt = json.loads(failure.read_bytes())
    assert receipt["selection_published"] is False
    assert claim.exists()
