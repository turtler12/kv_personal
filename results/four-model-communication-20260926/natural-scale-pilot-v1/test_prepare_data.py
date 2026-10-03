from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("scale_prepare", HERE / "prepare_data.py")
assert spec is not None and spec.loader is not None
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


def _check() -> dict:
    return {
        "prefix_ids": {"count": 200, "sha256": "a" * 64},
        "continuation_ids": {"count": 65, "sha256": "b" * 64},
        "target_ids": {"count": 64, "sha256": "c" * 64},
        "prefix_tokens": 200,
        "total_tokens_through_targets": 265,
        "split_character": 10,
        "prefix_sha256": "d" * 64,
        "continuation_sha256": "e" * 64,
    }


def _payload() -> dict:
    cases: list[dict] = []
    anchors: list[str] = []
    prior_assignments: dict[str, list[str]] = {}
    new_assignments: dict[str, list[str]] = {}
    article = 1
    for bucket in ("approximately-256", "approximately-512"):
        for index in range(64):
            case_id = f"prior-{bucket}-{index}"
            anchors.append(case_id)
            prior_assignments[case_id] = []
            new_assignments[case_id] = []
            cases.append({
                "id": case_id, "split": "train", "study_split": "training",
                "prefix_bucket": bucket, "article_sha256": f"{article:064x}",
                "training_origin": "reused_prior_coverage_train",
                "phi_prefix_quantile_stratum": index // 16 + 1,
                "render_checks": {alias: _check() for alias in prepare.ALIASES},
            })
            article += 1
    for prior_block in range(3):
        for anchor_id in anchors:
            anchor = next(row for row in cases if row["id"] == anchor_id)
            case_id = f"prior-new-{prior_block}-{anchor_id}"
            prior_assignments[anchor_id].append(case_id)
            cases.append({
                "id": case_id, "split": "train", "study_split": "training",
                "prefix_bucket": anchor["prefix_bucket"], "article_sha256": f"{article:064x}",
                "training_origin": "reused_prior_coverage_train",
                "matched_prior_case_id": anchor_id,
                "phi_prefix_token_delta": 0,
                "phi_prefix_quantile_stratum": anchor["phi_prefix_quantile_stratum"],
                "render_checks": {alias: _check() for alias in prepare.ALIASES},
            })
            article += 1
    prior_order = [
        {"step": block * 128 + index + 1, "block": block + 1, "case_id": case_id}
        for block, values in enumerate([
            anchors,
            *[[prior_assignments[case_id][block] for case_id in anchors] for block in range(3)],
        ])
        for index, case_id in enumerate(values)
    ]
    for block in range(12):
        for anchor_id in anchors:
            anchor = next(row for row in cases if row["id"] == anchor_id)
            case_id = f"fresh-{block}-{anchor_id}"
            new_assignments[anchor_id].append(case_id)
            cases.append({
                "id": case_id, "split": "train", "study_split": "training",
                "prefix_bucket": anchor["prefix_bucket"], "article_sha256": f"{article:064x}",
                "training_origin": "new_train", "matched_prior_case_id": anchor_id,
                "phi_prefix_token_delta": 0,
                "phi_prefix_quantile_stratum": anchor["phi_prefix_quantile_stratum"],
                "render_checks": {alias: _check() for alias in prepare.ALIASES},
            })
            article += 1
    for bucket in ("approximately-256", "approximately-512"):
        for index in range(32):
            cases.append({
                "id": f"dev-{bucket}-{index}", "split": "dev", "study_split": "validation",
                "prefix_bucket": bucket, "article_sha256": f"{article:064x}",
                "training_origin": "not_training",
                "render_checks": {alias: _check() for alias in prepare.ALIASES},
            })
            article += 1
    training_ids = [row["id"] for row in cases if row["study_split"] == "training"]
    validation_ids = [row["id"] for row in cases if row["study_split"] == "validation"]
    order = prepare._scale_order(prior_order, anchors, new_assignments)
    wrong: dict[str, str] = {}
    for split in ("training", "validation"):
        for bucket in ("approximately-256", "approximately-512"):
            rows = [row for row in cases if row["study_split"] == split
                    and row["prefix_bucket"] == bucket]
            for index, row in enumerate(rows):
                wrong[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    indexed = {row["id"]: row for row in cases}
    value = {
        "schema": prepare.SCHEMA,
        "seeds": {"training": prepare.TRAIN_SEED, "validation": prepare.VALIDATION_SEED},
        "scored_tokens": 64, "cases": cases, "training_ids": training_ids,
        "validation_ids": validation_ids, "training_order": order,
        "training_order_sha256": prepare.canonical_sha256(order),
        "epochs": 1, "blocks": 16, "updates": 2048,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
             "donor_case_id": wrong[row["id"]],
             "donor_article_sha256": indexed[wrong[row["id"]]]["article_sha256"]}
            for row in cases
        ],
        "prior_training": {
            "file": {"path": "/frozen/coverage.json", "bytes": 1, "sha256": "f" * 64},
            "payload_sha256": "e" * 64, "reused_case_ids": training_ids[:512],
            "reused_case_ids_sha256": prepare.canonical_sha256(training_ids[:512]),
            "prior_training_order": prior_order,
            "prior_training_order_sha256": prepare.canonical_sha256(prior_order),
            "anchor_order": anchors, "anchor_order_sha256": prepare.canonical_sha256(anchors),
        },
        "data_only": True, "quality_certified": False, "heldout_claimed": False,
    }
    value["payload_sha256"] = prepare.canonical_sha256(value)
    return value


def _rehash(value: dict) -> None:
    value["payload_sha256"] = prepare.canonical_sha256(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )


def test_validate_accepts_exact_16_block_schedule() -> None:
    value = _payload()
    prepare.validate_payload(value)
    assert value["training_order"][:512] == value["prior_training"]["prior_training_order"]
    assert all(set(row) == {"step", "block", "case_id"} for row in value["training_order"])


@pytest.mark.parametrize("mutation", ["article", "prior", "block", "match", "donor", "token"])
def test_validate_rejects_contract_drift(mutation: str) -> None:
    value = _payload()
    if mutation == "article":
        value["cases"][-1]["article_sha256"] = value["cases"][0]["article_sha256"]
    elif mutation == "prior":
        value["training_order"][0]["case_id"] = value["training_order"][1]["case_id"]
    elif mutation == "block":
        value["training_order"][512]["block"] = 6
    elif mutation == "match":
        new_row = next(row for row in value["cases"] if row["training_origin"] == "new_train")
        new_row["matched_prior_case_id"] = value["prior_training"]["anchor_order"][1]
    elif mutation == "donor":
        value["wrong_source_ids"][value["training_ids"][0]] = value["validation_ids"][0]
    else:
        value["cases"][0]["render_checks"]["qwen3"]["target_ids"]["count"] = 63
    value["training_order_sha256"] = prepare.canonical_sha256(value["training_order"])
    _rehash(value)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)


def test_scale_order_preserves_prior_and_uses_every_case_once() -> None:
    anchors = [f"anchor-{index}" for index in range(128)]
    prior = [{"step": index + 1, "block": 1, "case_id": case_id}
             for index, case_id in enumerate(anchors)]
    for block in range(1, 4):
        prior.extend({"step": block * 128 + index + 1, "block": block + 1,
                      "case_id": f"prior-{block}-{case_id}"}
                     for index, case_id in enumerate(anchors))
    assignments = {case_id: [f"new-{block}-{case_id}" for block in range(12)]
                   for case_id in anchors}
    order = prepare._scale_order(prior, anchors, assignments)
    assert order[:512] == prior
    assert len(order) == len({row["case_id"] for row in order}) == 2048
    assert [row["step"] for row in order] == list(range(1, 2049))
    assert [row["block"] for row in order] == [block for block in range(1, 17) for _ in range(128)]


def test_exposed_scan_ignores_tensor_bytes(tmp_path: Path) -> None:
    value = "1" * 64
    (tmp_path / "a.json").write_text('{"article_sha256":"' + value + '"}')
    (tmp_path / "ignored.pt").write_bytes(b'"article_sha256":"' + value.encode() + b'"')
    assert prepare.exposed_article_hashes(tmp_path) == {value}
