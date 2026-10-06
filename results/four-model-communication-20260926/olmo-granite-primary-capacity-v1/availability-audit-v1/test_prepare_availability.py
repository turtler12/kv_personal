from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "primary_capacity_auditor_test", HERE / "prepare_availability.py"
)
assert spec and spec.loader
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def render(
    document_sha: str, continuation_sha: str, prefix: int = 10
) -> dict[str, Any]:
    return {
        "prefix_ids": {"count": prefix, "sha256": "1" * 64},
        "continuation_ids": {"count": 65, "sha256": "2" * 64},
        "target_ids": {"count": 64, "sha256": "3" * 64},
        "prefix_tokens": prefix,
        "split_character": 3,
        "total_tokens_through_targets": prefix + 65,
        "prefix_sha256": document_sha,
        "continuation_sha256": continuation_sha,
    }


def row(
    bucket: str,
    stratum: str,
    index: int,
    *,
    case: str | None = None,
    article: str | None = None,
) -> dict[str, Any]:
    document, continuation = f"document-{index}", f"continuation-{index}"
    ds, cs = (
        hashlib.sha256(document.encode()).hexdigest(),
        hashlib.sha256(continuation.encode()).hexdigest(),
    )
    return {
        "id": case or f"case-{index}",
        "article_sha256": article or f"{index:064x}",
        "document": document,
        "document_sha256": ds,
        "continuation": continuation,
        "continuation_sha256": cs,
        "corpus_revision": "revision",
        "source_file_sha256": {"dev.parquet": "4" * 64},
        "split": "dev",
        "study_split": "candidate_validation",
        "prefix_bucket": bucket,
        "granite_prefix_quantile_stratum": stratum,
        "render_checks": {name: render(ds, cs) for name in a.ALIASES},
        "audit_only_eligible_candidate": True,
    }


def pool() -> list[dict[str, Any]]:
    rows = []
    index = 1
    for bucket in a.BUCKETS:
        for stratum in a.STRATA:
            for _ in range(8):
                rows.append(row(bucket, stratum, index))
                index += 1
    return rows


def fake_auditor() -> Any:
    def freeze(grouped, *, exposed_articles, exposed_cases):
        eligible = [
            dict(item, audit_only_eligible_candidate=True)
            for bucket in a.BUCKETS
            for item in grouped[bucket]
            if item["id"] not in exposed_cases
            and item["article_sha256"] not in exposed_articles
        ]
        counts = {
            bucket: {
                "eligible": len(grouped[bucket]),
                "by_quartile": {
                    q: sum(
                        r["granite_prefix_quantile_stratum"] == q
                        for r in grouped[bucket]
                    )
                    for q in a.STRATA
                },
            }
            for bucket in a.BUCKETS
        }
        return (
            {"eligible_candidates": eligible, "selection_performed": False},
            counts,
            {
                "globally_article_disjoint_assignment_exists": True,
                "selection_performed": False,
            },
        )

    return SimpleNamespace(freeze_dev_inventory=freeze)


def test_pool_validation_accepts_four_aliases_and_coherent_cross_bucket_id() -> None:
    rows = pool() + [row(a.BUCKETS[0], "q1", i) for i in range(65, 3754)]
    alias = copy.deepcopy(rows[0])
    alias["prefix_bucket"] = a.BUCKETS[1]
    alias["granite_prefix_quantile_stratum"] = "q1"
    alias["document"] = "bucket-specific"
    alias["document_sha256"] = hashlib.sha256(alias["document"].encode()).hexdigest()
    for evidence in alias["render_checks"].values():
        evidence["prefix_sha256"] = alias["document_sha256"]
    rows[32] = alias
    grouped = a.validate_pool_rows(rows)
    assert sum(map(len, grouped.values())) == 3753


def test_actual_pinned_metadata_prerequisites_validate_without_exposure_scan() -> None:
    raws, bindings = a.snapshot_fixed()
    audit, cohort, grouped = a.validate_inputs(raws, bindings)
    dependency = a.validate_dependency_equivalence(
        audit,
        raws["h_dependencies"],
        raws["h_dependencies_acceptance"],
        bindings["h_dependencies"],
    )
    assert sum(map(len, grouped.values())) == 3753
    assert len(cohort["validation_cases"]) == 64
    assert dependency["four_tokenizers"] == ["granite", "olmo2", "phi3", "qwen3"]


@pytest.mark.parametrize(
    "mutation,message",
    [
        (lambda r: r[0].update(article_sha256="bad"), "identity"),
        (lambda r: r[0]["render_checks"].pop("phi3"), "render"),
        (lambda r: r[1].update(id=r[0]["id"]), "duplicate"),
    ],
)
def test_pool_validation_rejects_identity_render_and_local_duplicates(
    mutation, message
) -> None:
    rows = pool() + [row(a.BUCKETS[0], "q1", i) for i in range(65, 3754)]
    mutation(rows)
    with pytest.raises(a.AuditError, match=message):
        a.validate_pool_rows(rows)


def test_build_payload_excludes_current_exposure_and_never_selects() -> None:
    rows = pool() + [row(a.BUCKETS[0], "q1", i) for i in range(65, 3754)]
    grouped = a.validate_pool_rows(rows)
    cohort_rows = [
        {"id": f"gh-{i}", "article_sha256": f"{10000 + i:064x}"} for i in range(64)
    ]
    cohort = {"validation_cases": cohort_rows}
    cases = {r["id"] for r in cohort_rows} | {rows[0]["id"]}
    articles = {r["article_sha256"] for r in cohort_rows} | {rows[0]["article_sha256"]}
    audit = {
        "payload_sha256": "a" * 64,
        "inventory": {"eligible_inventory_sha256": "b" * 64},
    }
    payload = a.build_payload(
        fake_auditor(),
        audit,
        cohort,
        grouped,
        (articles, cases, [], []),
        {},
        {"equivalent": True},
    )
    assert payload["selection_performed"] is False and payload["data_selected"] is False
    assert rows[0]["id"] not in {
        r["id"] for r in payload["inventory"]["eligible_candidates"]
    }
    assert payload["exposure_closure"]["gh64_case_ids_exposed"] is True


def test_build_payload_rejects_missing_gh_exposure() -> None:
    grouped = a.validate_pool_rows(
        pool() + [row(a.BUCKETS[0], "q1", i) for i in range(65, 3754)]
    )
    cohort = {
        "validation_cases": [
            {"id": f"gh-{i}", "article_sha256": f"{10000 + i:064x}"} for i in range(64)
        ]
    }
    with pytest.raises(a.AuditError, match="GH64"):
        a.build_payload(
            fake_auditor(),
            {"payload_sha256": "a", "inventory": {"eligible_inventory_sha256": "b"}},
            cohort,
            grouped,
            (set(), set(), [], []),
            {},
            {},
        )


def test_claim_is_durable_and_one_shot(tmp_path: Path) -> None:
    claim = tmp_path / "claim"
    a.acquire_claim(claim)
    assert claim.is_file()
    with pytest.raises(FileExistsError):
        a.acquire_claim(claim)


def test_publication_is_exclusive_and_atomic(tmp_path: Path) -> None:
    output = tmp_path / "audit.json"
    a.publish_json(output, {"schema": "one"})
    assert json.loads(output.read_bytes()) == {"schema": "one"}
    with pytest.raises(FileExistsError):
        a.publish_json(output, {"schema": "two"})
    assert not list(tmp_path.glob(".audit.json.*"))


def test_publication_retries_short_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = a.os.write

    def short(descriptor: int, raw: bytes) -> int:
        return original(descriptor, raw[: max(1, len(raw) // 3)])

    monkeypatch.setattr(a.os, "write", short)
    output = tmp_path / "audit.json"
    value = {"schema": "large", "payload": "x" * 10000}
    a.publish_json(output, value)
    assert json.loads(output.read_bytes()) == value


def test_runtime_dependency_snapshot_brackets_regular_and_symlink_files(
    tmp_path: Path,
) -> None:
    regular = tmp_path / "regular"
    regular.write_bytes(b"fixed")
    link = tmp_path / "link"
    link.symlink_to(regular.name)
    digest = hashlib.sha256(b"fixed").hexdigest()
    direct = a.snapshot_dependency_path(regular, {"bytes": 5, "sha256": digest})
    linked = a.snapshot_dependency_path(
        link,
        {"bytes": 5, "sha256": digest, "symlink_target": regular.name},
    )
    assert direct["sha256"] == linked["sha256"] == digest
    regular.write_bytes(b"wrong")
    with pytest.raises(a.AuditError, match="content changed"):
        a.snapshot_dependency_path(
            link,
            {"bytes": 5, "sha256": digest, "symlink_target": regular.name},
        )


def test_run_claim_precedes_both_scans_and_output_follows_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events = []
    snapshots = 0

    def fixed():
        nonlocal snapshots
        snapshots += 1
        return (
            {
                "gh_auditor": b"",
                "count_compatibility": b"",
                "h_dependencies": b"",
                "h_dependencies_acceptance": b"",
            },
            {"h_dependencies": {}},
        )

    monkeypatch.setattr(a, "snapshot_fixed", fixed)
    auditor = SimpleNamespace(
        identities_from_raw=lambda *_: None,
        exposure_inventory=lambda **_: events.append(
            ("scan", (tmp_path / "claim").exists(), (tmp_path / "out").exists())
        )
        or (set(), set(), [], []),
    )
    compatibility = SimpleNamespace(parse_exact_count_receipt=lambda p, r, f: f(p, r))
    monkeypatch.setattr(
        a,
        "compile_verified",
        lambda name, *_: auditor if "auditor" in name else compatibility,
    )
    monkeypatch.setattr(a, "validate_inputs", lambda *_: ({}, {}, {}))
    monkeypatch.setattr(a, "validate_dependency_equivalence", lambda *_: {})
    monkeypatch.setattr(a, "snapshot_runtime_dependencies", lambda *_: {"files": []})
    monkeypatch.setattr(a, "build_payload", lambda *_: {"schema": a.SCHEMA})
    a.run(
        output=tmp_path / "out", failure=tmp_path / "failure", claim=tmp_path / "claim"
    )
    assert events == [("scan", True, False), ("scan", True, False)]
    assert snapshots == 2


def test_source_contains_no_selection_model_tensor_network_or_enumeration() -> None:
    source = (HERE / "prepare_availability.py").read_text()
    assert "enumerate_dev_candidates" not in source
    assert "torch" not in source and "requests" not in source and "urllib" not in source
    assert '"selection_performed": False' in source
