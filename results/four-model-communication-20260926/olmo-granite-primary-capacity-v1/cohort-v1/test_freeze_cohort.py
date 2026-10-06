from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


freeze = load(HERE / "freeze_cohort.py", "h_primary_capacity_freezer_test")
selector = load(
    HERE / "select_frozen_cohort.py", "h_primary_capacity_selector_for_freezer_test"
)


def binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def candidate(bucket: str, stratum: str, index: int) -> dict[str, Any]:
    article = selector.canonical([bucket, stratum, index])
    return {
        "id": f"wikitext-dev-{article[:24]}",
        "article_sha256": article,
        "corpus_revision": "revision",
        "source_file_sha256": {"validation.parquet": "f" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {"olmo2": {"prefix_tokens": 100 + index}},
        "document": "prefix",
        "document_sha256": "d" * 64,
        "continuation": " continuation",
        "continuation_sha256": "c" * 64,
        "audit_only_eligible_candidate": True,
    }


def inventory(per_group: int = 9) -> dict[str, Any]:
    rows = [
        candidate(bucket, stratum, index)
        for bucket in selector.BUCKETS
        for stratum in selector.STRATA
        for index in range(per_group)
    ]
    return {
        "split": "dev",
        "study_split": "candidate_validation",
        "eligible_candidates": rows,
        "eligible_case_ids_sha256": selector.canonical([row["id"] for row in rows]),
        "eligible_inventory_sha256": selector.canonical(rows),
        "selection_performed": False,
    }


def validated() -> dict[str, Any]:
    inv = inventory()
    bindings = {
        name: {"path": f"/{name}", "bytes": 1, "sha256": "a" * 64}
        for name in freeze.PATHS
    }
    return {
        "audit": {"inventory": inv},
        "selector": selector,
        "bindings": bindings,
        "exposure": (set(), set(), [], []),
        "snapshot_identities": {},
    }


def review_overrides(
    tmp_path: Path,
    *,
    selector_path: Path | None = None,
    selector_reviewed_path: Path | None = None,
) -> dict[str, Path]:
    configured_selector = selector_path or freeze.PATHS["selector"]
    reviewed_selector = selector_reviewed_path or configured_selector
    selector_review_path = tmp_path / "selector-review.json"
    selector_review = {
        "schema": "olmo-granite-primary-capacity-selector-code-review/v1",
        "verdict": "APPROVE_OUTCOME_BLIND_PRIMARY_CAPACITY_DEV64_SELECTOR",
        "approved": True,
        "reviewed_by": "synthetic-test-reviewer",
        "files": {
            "select_frozen_cohort.py": binding(reviewed_selector),
            "test_select_frozen_cohort.py": binding(freeze.PATHS["selector_tests"]),
        },
        **freeze.FLAGS,
    }
    selector_review_path.write_text(json.dumps(selector_review))
    overrides = {
        "selector": configured_selector,
        "selector_review": selector_review_path,
    }
    configured = freeze.configured_paths(overrides)
    freezer_review_path = tmp_path / "freezer-review.json"
    configured["freezer_review"] = freezer_review_path
    freezer_files = set(configured) - {"freezer_review"}
    freezer_review = {
        "schema": "olmo-granite-primary-capacity-cohort-freezer-code-review/v1",
        "verdict": "APPROVE_ONE_SHOT_PRIMARY_CAPACITY_DEV64_FREEZER",
        "approved": True,
        "reviewed_by": "synthetic-test-reviewer",
        "files": {name: binding(configured[name]) for name in freezer_files},
        **freeze.FLAGS,
    }
    freezer_review_path.write_text(json.dumps(freezer_review))
    overrides["freezer_review"] = freezer_review_path
    return overrides


def test_finalize_produces_capture_compatible_h_dev64() -> None:
    payload = freeze.finalize(validated())
    assert payload["schema"] == "olmo-granite-primary-capacity-cases/v1"
    assert payload["selection_seed"] == 2026100501
    assert payload["runtime_seed"] == 2026100222
    assert len(payload["validation_cases"]) == 64
    assert len(set(payload["validation_ids"])) == 64
    assert len({row["article_sha256"] for row in payload["validation_cases"]}) == 64
    storage = payload["storage_projection"]
    assert storage["source_layers"] == 32
    assert storage["source_width"] == 8192
    assert storage["source_capture_files"] == 64
    assert storage["source_capture_raw_bytes"] == (
        storage["olmo_source_prefix_tokens"] * 32 * 8192 * 4
    )
    assert payload["payload_sha256"] == freeze.canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )
    assert all(payload[key] is False for key in freeze.FLAGS)


def test_finalize_rejects_any_current_exposure() -> None:
    value = validated()
    first = value["audit"]["inventory"]["eligible_candidates"][0]
    value["exposure"] = ({first["article_sha256"]}, set(), [], [])
    with pytest.raises(freeze.FreezeError, match="selection failed"):
        freeze.finalize(value)


def test_actual_audit_and_acceptance_replay_without_exposure_scan() -> None:
    audit_path = freeze.PATHS["audit"]
    acceptance_path = freeze.PATHS["audit_acceptance"]
    audit = json.loads(audit_path.read_text())
    acceptance = json.loads(acceptance_path.read_text())
    bindings = {
        name: binding(path) for name, path in freeze.PATHS.items() if path.exists()
    }
    freeze.validate_audit(audit, acceptance, selector, bindings)
    assert len(audit["inventory"]["eligible_candidates"]) == 3632
    assert acceptance["unique_case_count"] == acceptance["unique_article_count"] == 1956


def test_actual_bound_prerequisites_with_synthetic_current_exposure_only(
    tmp_path: Path,
) -> None:
    overrides = review_overrides(tmp_path)

    audit = json.loads(freeze.PATHS["audit"].read_text())
    closure = audit["exposure_closure"]
    status = next(
        row for row in closure["inputs"] if row["path"].endswith("/status.json")
    )
    assert status["bytes"] == 787897
    assert (
        status["sha256"]
        == "c02fb7ce81ced640d70a5fc26218e40cef56c09ea3592f8ed6d3196a01cf8367"
    )
    current_exposure = (
        {f"article-{index}" for index in range(closure["article_count"])},
        {f"case-{index}" for index in range(closure["case_count"])},
        closure["inputs"],
        [
            {
                **binding(freeze.PATHS[name]),
                "parse_status": "audit_only_not_exposure",
            }
            for name in ("audit", "audit_acceptance")
        ],
    )
    result = freeze.validate_prerequisites(
        paths=overrides,
        current_exposure=current_exposure,
    )
    assert result["audit"]["payload_sha256"] == audit["payload_sha256"]
    assert result["acceptance"]["approved"] is True


def test_unreviewed_selector_never_executes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = tmp_path / "executed"
    hostile = tmp_path / "select_frozen_cohort.py"
    hostile.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('executed')\n"
    )
    overrides = review_overrides(
        tmp_path,
        selector_path=hostile,
        selector_reviewed_path=freeze.PATHS["selector"],
    )
    monkeypatch.setitem(freeze.FIXED_SHA256, "selector", binding(hostile)["sha256"])
    with pytest.raises(freeze.FreezeError, match="code review changed"):
        freeze.validate_prerequisites(
            paths=overrides,
            current_exposure=(set(), set(), [], []),
        )
    assert not sentinel.exists()


def test_read_regular_rejects_symlink(tmp_path: Path) -> None:
    source = tmp_path / "source.json"
    source.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(source)
    with pytest.raises(freeze.FreezeError, match="regular nonsymlink"):
        freeze.read_regular(link)


def test_snapshot_caches_identity_from_same_verified_read_before_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "fixed.json"
    path.write_text("original")
    real_snapshot = freeze._read_regular_snapshot

    def replace_after_read(target: Path) -> tuple[Any, ...]:
        captured = real_snapshot(target)
        replacement = tmp_path / "replacement.json"
        replacement.write_text("replaced")
        replacement.replace(target)
        return captured

    monkeypatch.setattr(freeze, "_read_regular_snapshot", replace_after_read)
    snapshots = freeze.Snapshots()
    raw, _ = snapshots.get(path)
    assert raw == b"original"
    with pytest.raises(freeze.FreezeError, match="fixed prerequisite changed"):
        freeze.revalidate_snapshot_identities(snapshots.identities)


def test_scan_treats_only_exact_verified_h_artifacts_as_audit_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit_path = tmp_path / "audit.json"
    acceptance_path = tmp_path / "acceptance.json"
    other_path = tmp_path / "other.json"
    audit_path.write_text('{"schema":"audit"}')
    acceptance_path.write_text('{"schema":"acceptance"}')
    other_path.write_text('{"case_id":"case-1"}')
    raws = {
        "audit": audit_path.read_bytes(),
        "audit_acceptance": acceptance_path.read_bytes(),
    }
    bindings = {
        "audit": binding(audit_path),
        "audit_acceptance": binding(acceptance_path),
    }
    values = {
        "audit": json.loads(raws["audit"]),
        "audit_acceptance": json.loads(raws["audit_acceptance"]),
    }
    delegated: list[str] = []

    def fallback(path: Path, _raw: bytes) -> tuple[set[str], set[str], bool]:
        delegated.append(path.name)
        return set(), {"case-1"}, False

    auditor = SimpleNamespace(identities_from_raw=fallback)

    def exposure_inventory(*, results_root: Path) -> tuple[Any, ...]:
        articles: set[str] = set()
        cases: set[str] = set()
        inputs: list[dict[str, Any]] = []
        ignored: list[dict[str, Any]] = []
        for path in sorted(results_root.glob("*.json")):
            raw = path.read_bytes()
            found_articles, found_cases, audit_only = auditor.identities_from_raw(
                path, raw
            )
            row = {**binding(path), "parse_status": "audit_only_not_exposure"}
            if audit_only:
                ignored.append(row)
            elif found_articles or found_cases:
                articles |= found_articles
                cases |= found_cases
                inputs.append(binding(path))
        return articles, cases, inputs, ignored

    auditor.exposure_inventory = exposure_inventory
    compatibility = SimpleNamespace(
        parse_exact_count_receipt=lambda path, raw, parser: parser(path, raw)
    )
    monkeypatch.setattr(freeze, "RESULTS", tmp_path)
    observed = freeze._scan_exposure(
        {"exposure_auditor": auditor, "count_compatibility": compatibility},
        raws,
        bindings,
        values,
    )
    assert delegated == ["other.json"]
    assert observed[1] == {"case-1"}
    assert {row["sha256"] for row in observed[3]} == {
        bindings["audit"]["sha256"],
        bindings["audit_acceptance"]["sha256"],
    }


def test_scan_rejects_changed_verified_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "audit.json"
    path.write_text('{"schema":"changed"}')
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text("{}")
    bindings = {"audit": binding(path), "audit_acceptance": binding(acceptance)}
    raws = {"audit": b'{"schema":"expected"}', "audit_acceptance": b"{}"}
    values = {"audit": {"schema": "expected"}, "audit_acceptance": {}}
    auditor = SimpleNamespace(identities_from_raw=lambda *_args: (set(), set(), False))

    def scan(*, results_root: Path) -> tuple[Any, ...]:
        auditor.identities_from_raw(path, path.read_bytes())
        return set(), set(), [], []

    auditor.exposure_inventory = scan
    compatibility = SimpleNamespace(
        parse_exact_count_receipt=lambda path, raw, parser: parser(path, raw)
    )
    monkeypatch.setattr(freeze, "RESULTS", tmp_path)
    with pytest.raises(freeze.FreezeError, match="audit changed"):
        freeze._scan_exposure(
            {"exposure_auditor": auditor, "count_compatibility": compatibility},
            raws,
            bindings,
            values,
        )


def test_review_shaped_json_has_zero_identities_without_an_exemption(
    tmp_path: Path,
) -> None:
    overrides = review_overrides(tmp_path)
    auditor = freeze._compile(
        freeze.read_regular(freeze.PATHS["exposure_auditor"]),
        freeze.PATHS["exposure_auditor"],
        "h_review_shape_exposure_auditor",
    )
    compatibility = freeze._compile(
        freeze.read_regular(freeze.PATHS["count_compatibility"]),
        freeze.PATHS["count_compatibility"],
        "h_review_shape_count_compatibility",
    )
    for path in (overrides["selector_review"], overrides["freezer_review"]):
        raw = path.read_bytes()
        observed = compatibility.parse_exact_count_receipt(
            path,
            raw,
            auditor.identities_from_raw,
        )
        assert observed == (set(), set(), False)


def test_publish_is_exclusive_and_write_all_handles_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    freeze._publish(output, {"value": 1})
    with pytest.raises(FileExistsError):
        freeze._publish(output, {"value": 2})
    assert json.loads(output.read_text()) == {"value": 1}

    real_write = freeze.os.write
    calls = 0

    def partial(descriptor: int, raw: Any) -> int:
        nonlocal calls
        calls += 1
        return real_write(descriptor, bytes(raw[: max(1, len(raw) // 3)]))

    second = tmp_path / "partial.json"
    monkeypatch.setattr(freeze.os, "write", partial)
    freeze._publish(second, {"payload": "x" * 1000})
    assert json.loads(second.read_text())["payload"] == "x" * 1000
    assert calls > 1


def test_publish_detects_swap_after_link_and_preserves_competitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "result.json"
    real_link = freeze.os.link

    def swap(source: Any, destination: Any) -> None:
        real_link(source, destination)
        Path(destination).unlink()
        Path(destination).write_text("competitor")

    monkeypatch.setattr(freeze.os, "link", swap)
    with pytest.raises(freeze.FreezeError, match="ownership changed"):
        freeze._publish(output, {"value": 1})
    assert output.read_text() == "competitor"


def test_run_publication_swap_preserves_competitor_and_writes_distinct_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "cases.json"
    failure = tmp_path / "failure.json"
    claim = tmp_path / "claim.json"
    value = validated()
    value["scan"] = lambda: value["exposure"]
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: value)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"schema": "ok"})
    real_link = freeze.os.link

    def swap_output_only(source: Any, destination: Any) -> None:
        real_link(source, destination)
        if Path(destination) == output:
            Path(destination).unlink()
            Path(destination).write_text("competitor")

    monkeypatch.setattr(freeze.os, "link", swap_output_only)
    with pytest.raises(freeze.FreezeError, match="ownership changed"):
        freeze.run(output=output, failure=failure, claim=claim)
    assert output.read_text() == "competitor"
    receipt = json.loads(failure.read_text())
    assert receipt["selection_published"] is False
    assert receipt["error_message"] == "published destination ownership changed"


def test_run_claims_once_and_rechecks_exposure_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "cases.json"
    failure = tmp_path / "failure.json"
    claim = tmp_path / "claim.json"
    before = (set(), set(), [], [])
    value = validated()
    value["scan"] = lambda: before
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: value)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"schema": "ok"})
    assert freeze.run(output=output, failure=failure, claim=claim) == {"schema": "ok"}
    assert output.exists() and claim.exists() and not failure.exists()
    with pytest.raises(freeze.FreezeError, match="claim already exists"):
        freeze.run(output=tmp_path / "second.json", failure=failure, claim=claim)


def test_run_preserves_failure_when_exposure_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "cases.json"
    failure = tmp_path / "failure.json"
    claim = tmp_path / "claim.json"
    value = validated()
    value["scan"] = lambda: ({"changed"}, set(), [], [])
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: value)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"schema": "ok"})
    with pytest.raises(freeze.FreezeError, match="exposure closure changed"):
        freeze.run(output=output, failure=failure, claim=claim)
    assert not output.exists()
    assert json.loads(failure.read_text())["selection_published"] is False


def test_run_rechecks_all_cached_input_identities_before_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "cases.json"
    failure = tmp_path / "failure.json"
    claim = tmp_path / "claim.json"
    fixed = tmp_path / "fixed.json"
    fixed.write_text("original")
    identity = freeze._identity(fixed.lstat())
    before = (set(), set(), [], [])
    value = validated()
    value["snapshot_identities"] = {str(fixed): identity}

    def scan() -> tuple[Any, ...]:
        replacement = tmp_path / "replacement.json"
        replacement.write_text("replaced")
        replacement.replace(fixed)
        return before

    value["scan"] = scan
    monkeypatch.setattr(freeze, "validate_prerequisites", lambda: value)
    monkeypatch.setattr(freeze, "finalize", lambda _validated: {"schema": "ok"})
    with pytest.raises(freeze.FreezeError, match="fixed prerequisite changed"):
        freeze.run(output=output, failure=failure, claim=claim)
    assert not output.exists()
    assert failure.exists()
