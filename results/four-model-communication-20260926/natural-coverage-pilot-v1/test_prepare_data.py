from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("distillation_prepare", HERE / "prepare_data.py")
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
    cases = []
    reused_by_bucket: dict[str, list[str]] = {}
    assignments: dict[str, list[str]] = {}
    for study_split, source_split, per_bucket in (("training", "train", 256),
                                                   ("validation", "dev", 16)):
        for bucket in ("approximately-256", "approximately-512"):
            reused_by_bucket[bucket] = []
            for index in range(per_bucket):
                ordinal = len(cases)
                row = {
                    "id": f"{source_split}-{bucket}-{index}",
                    "split": source_split,
                    "study_split": study_split,
                    "prefix_bucket": bucket,
                    "article_sha256": f"{ordinal + 1:064x}",
                    "training_origin": (
                        "not_training" if study_split == "validation"
                        else "reused_prior_train" if index < 64 else "new_train"
                    ),
                    "render_checks": {alias: _check() for alias in prepare.ALIASES},
                }
                if study_split == "training" and index < 64:
                    row["phi_prefix_quantile_stratum"] = index // 16 + 1
                    reused_by_bucket[bucket].append(row["id"])
                    assignments[row["id"]] = []
                elif study_split == "training":
                    prior_id = reused_by_bucket[bucket][(index - 64) % 64]
                    row.update({
                        "matched_prior_case_id": prior_id,
                        "phi_prefix_token_delta": 0,
                        "phi_prefix_quantile_stratum": (index - 64) % 64 // 16 + 1,
                    })
                    assignments[prior_id].append(row["id"])
                cases.append(row)
    training_ids = [row["id"] for row in cases if row["study_split"] == "training"]
    validation_ids = [row["id"] for row in cases if row["study_split"] == "validation"]
    wrong = {}
    for study_split in ("training", "validation"):
        for bucket in ("approximately-256", "approximately-512"):
            rows = [row for row in cases if row["study_split"] == study_split
                    and row["prefix_bucket"] == bucket]
            for index, row in enumerate(rows):
                wrong[row["id"]] = rows[(index + 1) % len(rows)]["id"]
    reused_ids = [row["id"] for row in cases if row["training_origin"] == "reused_prior_train"]
    order = prepare._coverage_order(reused_ids, assignments)
    value = {
        "schema": prepare.SCHEMA,
        "seeds": {"training": prepare.TRAIN_SEED, "validation": prepare.VALIDATION_SEED},
        "scored_tokens": 64,
        "cases": cases,
        "training_ids": training_ids,
        "validation_ids": validation_ids,
        "training_order": order,
        "training_order_sha256": prepare.canonical_sha256(order),
        "epochs": 1,
        "blocks": 4,
        "updates": 512,
        "wrong_source_ids": wrong,
        "wrong_source_evidence": [
            {"case_id": row["id"], "case_article_sha256": row["article_sha256"],
             "donor_case_id": wrong[row["id"]],
             "donor_article_sha256": next(
                 candidate["article_sha256"] for candidate in cases
                 if candidate["id"] == wrong[row["id"]]
             )}
            for row in cases
        ],
        "prior_training": {
            "file": {"path": "/frozen/cases-v1.json", "bytes": 1, "sha256": "f" * 64},
            "payload_sha256": "e" * 64,
            "reused_case_ids": reused_ids,
            "reused_case_ids_sha256": prepare.canonical_sha256(reused_ids),
            "prior_epoch1_order": reused_ids,
            "prior_epoch1_order_sha256": prepare.canonical_sha256(reused_ids),
        },
        "data_only": True,
        "quality_certified": False,
        "heldout_claimed": False,
    }
    value["payload_sha256"] = prepare.canonical_sha256(value)
    return value


def _rehash(value: dict) -> None:
    value["payload_sha256"] = prepare.canonical_sha256(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )


def test_validate_accepts_exact_split_and_schedule() -> None:
    value = _payload()
    prepare.validate_payload(value)
    assert {row["case_id"] for row in value["training_order"]} == set(value["training_ids"])


@pytest.mark.parametrize("mutation", ["overlap", "block", "donor", "token", "partition", "match"])
def test_validate_rejects_inventory_and_geometry_drift(mutation: str) -> None:
    value = _payload()
    if mutation == "overlap":
        value["cases"][-1]["article_sha256"] = value["cases"][0]["article_sha256"]
    elif mutation == "block":
        value["training_order"][0]["case_id"] = value["training_order"][1]["case_id"]
        value["training_order_sha256"] = prepare.canonical_sha256(value["training_order"])
    elif mutation == "donor":
        value["wrong_source_ids"][value["training_ids"][0]] = value["validation_ids"][0]
    elif mutation == "token":
        value["cases"][0]["render_checks"]["qwen3"]["target_ids"]["count"] = 63
    elif mutation == "partition":
        value["cases"][0]["study_split"] = "validation"
    else:
        value["cases"][128]["matched_prior_case_id"] = value["prior_training"][
            "reused_case_ids"
        ][1]
    _rehash(value)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)


def test_exposed_scan_includes_metadata_but_not_tensor_bytes(tmp_path: Path) -> None:
    first, second = "1" * 64, "2" * 64
    (tmp_path / "a.json").write_text('{"article_sha256":"' + first + '"}')
    (tmp_path / "b.md").write_text('"article_sha256": "' + second + '"')
    (tmp_path / "ignored.pt").write_bytes(b'"article_sha256":"' + first.encode() + b'"')
    assert prepare.exposed_article_hashes(tmp_path) == {first, second}


def test_block_order_is_deterministic_and_each_case_once() -> None:
    ids = [f"case-{index}" for index in range(128)]
    assignments = {case_id: [f"{case_id}-new-{block}" for block in range(3)]
                   for case_id in ids}
    first = prepare._coverage_order(ids, assignments)
    assert first == prepare._coverage_order(ids, assignments)
    assert len(first) == 512
    assert len({row["case_id"] for row in first}) == 512
    assert [row["step"] for row in first] == list(range(1, 513))
    assert [row["block"] for row in first] == [block for block in range(1, 5) for _ in range(128)]
    assert [row["case_id"] for row in first[:128]] == ids
