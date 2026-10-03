"""Freeze outcome-blind, within-bucket wrong-source controls for both endpoints."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_SHA256 = "97720edec35e67686046342f0264d2e29244472987a051b7edceec32c9d10266"


def permutation(rows: list[dict]) -> list[dict]:
    if len(rows) != 64 or len({r["id"] for r in rows}) != 64:
        raise ValueError("expected exactly 64 unique validation cases")
    buckets = ("approximately-256", "approximately-512")
    groups = {bucket: [r for r in rows if r["prefix_bucket"] == bucket] for bucket in buckets}
    if any(len(group) != 32 for group in groups.values()):
        raise ValueError("expected 32 cases in each frozen bucket")
    donor = {
        row["id"]: group[(index + 1) % len(group)]
        for group in groups.values() for index, row in enumerate(group)
    }
    result = []
    for row in rows:
        other = donor[row["id"]]
        if row["article_sha256"] == other["article_sha256"]:
            raise ValueError("wrong source must belong to a different article")
        result.append({
            "case_id": row["id"], "donor_id": other["id"],
            "prefix_bucket": row["prefix_bucket"],
            "case_article_sha256": row["article_sha256"],
            "donor_article_sha256": other["article_sha256"],
            "correct_source_prefix_tokens": row["render_checks"]["olmo2"]["prefix_tokens"],
            "donor_source_prefix_tokens": other["render_checks"]["olmo2"]["prefix_tokens"],
        })
    return result


def main() -> None:
    data_path = ROOT / "data-v1/cases-v1.json"
    raw = data_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("frozen data changed")
    data = json.loads(raw)
    rows = permutation(data["validation_cases"])
    if [r["case_id"] for r in rows] != data["validation_ids"]:
        raise ValueError("validation order changed")
    result = {
        "schema": "olmo-granite-route-wrong-source-plan/v1",
        "data_sha256": DATA_SHA256,
        "algorithm": "cyclic-next-within-bucket-in-frozen-validation-order",
        "same_donor_at_both_endpoints": True,
        "resampling": "transfer_controls.resample_wrong_source(donor_content, correct_source_token_count)",
        "resampling_helper_sha256": "b7f2c03b2e81a8120f2b0f1173a34e0c7e579fae7e9b85c6e83732dcc2b421f8",
        "alignment": "correct-source geometry to recipient plan after donor resampling",
        "proof_required": ["donor identity", "shape", "finite", "nonalias", "unchanged donor", "cached-suffix-only recipient"],
        "permutation": rows,
        "quality_certified": False, "qualification_allowed": False,
        "route_qualified": False, "promotion_allowed": False, "winner_selected": False,
    }
    with (ROOT / "wrong-source-plan-v1.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
