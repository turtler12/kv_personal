from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("relative_prepare", HERE / "prepare_data.py")
assert spec is not None and spec.loader is not None
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def _payload() -> dict:
    cases = []
    for bucket in ("approximately-256", "approximately-512"):
        for index in range(16):
            checks = {
                alias: {
                    "prefix_ids": {"count": 200, "sha256": "a" * 64},
                    "continuation_ids": {"count": 65, "sha256": "b" * 64},
                    "target_ids": {"count": 64, "sha256": "c" * 64},
                    "prefix_tokens": 200, "total_tokens_through_targets": 265,
                    "split_character": 10, "prefix_sha256": "d" * 64,
                    "continuation_sha256": "e" * 64,
                } for alias in prepare.ALIASES
            }
            cases.append({"id": f"{bucket}-{index}", "article_sha256": f"{len(cases):064x}",
                          "document_sha256": f"{len(cases) + 100:064x}",
                          "prefix_bucket": bucket, "render_checks": checks})
    wrong = {}
    for bucket in ("approximately-256", "approximately-512"):
        rows = [row for row in cases if row["prefix_bucket"] == bucket]
        for index, row in enumerate(rows):
            wrong[row["id"]] = rows[(index + 1) % 16]["id"]
    evidence = [{"case_id": row["id"], "case_article_sha256": row["article_sha256"],
                 "case_document_sha256": row.get("document_sha256"),
                 "donor_case_id": wrong[row["id"]],
                 "donor_article_sha256": next(x for x in cases if x["id"] == wrong[row["id"]])["article_sha256"],
                 "donor_document_sha256": next(x for x in cases if x["id"] == wrong[row["id"]]).get("document_sha256")}
                for row in cases]
    value = {"schema": prepare.SCHEMA, "scored_tokens": 64, "cases": cases,
             "wrong_source_ids": wrong, "wrong_source_evidence": evidence, "quality_certified": False,
             "heldout_claimed": False, "training_authorized": False}
    value["payload_sha256"] = prepare.canonical_sha256(value)
    return value


def test_validate_accepts_exact_inventory() -> None:
    prepare.validate_payload(_payload())


@pytest.mark.parametrize("mutation", ["duplicate", "self", "tokens", "limit"])
def test_validate_rejects_identity_geometry_and_limit_drift(mutation: str) -> None:
    value = _payload()
    if mutation == "duplicate":
        value["cases"][1]["article_sha256"] = value["cases"][0]["article_sha256"]
    elif mutation == "self":
        first = value["cases"][0]["id"]
        value["wrong_source_ids"][first] = first
    elif mutation == "tokens":
        value["cases"][0]["render_checks"]["qwen3"]["target_ids"]["count"] = 63
    else:
        value["cases"][0]["render_checks"]["qwen3"]["prefix_tokens"] = 1025
    value["payload_sha256"] = prepare.canonical_sha256({k: v for k, v in value.items() if k != "payload_sha256"})
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)


def test_exposed_hash_scan_uses_only_text_metadata(tmp_path: Path) -> None:
    digest = "1" * 64
    (tmp_path / "a.json").write_text('{"article_sha256":"' + digest + '"}')
    (tmp_path / "binary.pt").write_bytes(b'"article_sha256":"' + digest.encode() + b'"')
    assert prepare.exposed_article_hashes(tmp_path) == {digest}
