from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location(
    "coverage_prepare", HERE / "prepare_data.py"
)
assert SPEC is not None and SPEC.loader is not None
prepare = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = prepare
SPEC.loader.exec_module(prepare)


def artifacts() -> tuple[dict, dict, dict]:
    payload = json.loads((HERE / "cases-v1.json").read_text())
    original = json.loads((ROOT / "natural-scale-pilot-v1/cases-v1.json").read_text())
    duration = json.loads(
        (ROOT / "natural-pure-kl-duration-v1/cases-v1.json").read_text()
    )
    return payload, original, duration


def redigest(payload: dict) -> None:
    payload["payload_sha256"] = prepare.canonical(
        {key: value for key, value in payload.items() if key != "payload_sha256"}
    )


def test_frozen_payload_replays_duration_and_validates_standalone() -> None:
    payload, original, duration = artifacts()
    replay = duration["training_schedule"][:2048]
    prepare.validate_payload(payload, original, original_order=replay)
    prepare.validate_payload(payload)
    assert payload["training_schedule"][:2048] == replay
    assert len(payload["training_schedule"]) == 8192
    assert len(set(payload["training_ids"])) == 8192
    assert len(payload["capture_reuse_ids"]) == 2048
    assert len(payload["capture_required_ids"]) == 6208
    assert payload["exposed_article_count_before_selection"] == 6612


def test_quartile_labels_are_recomputed_from_frozen_cuts() -> None:
    payload, original, duration = artifacts()
    row = next(
        row for row in payload["cases"][2048:] if row.get("phi_prefix_quantile_stratum")
    )
    row["phi_prefix_quantile_stratum"] = (
        "q4" if row["phi_prefix_quantile_stratum"] != "q4" else "q1"
    )
    redigest(payload)
    with pytest.raises(prepare.DataError, match="quartile label"):
        prepare.validate_payload(
            payload, original, original_order=duration["training_schedule"][:2048]
        )


@pytest.mark.parametrize("mutation", ["duplicate", "reorder"])
def test_replay_prefix_rejects_corruption(mutation: str) -> None:
    payload, original, duration = artifacts()
    if mutation == "duplicate":
        payload["training_schedule"][1] = copy.deepcopy(payload["training_schedule"][0])
    else:
        payload["training_schedule"][0], payload["training_schedule"][2048] = (
            payload["training_schedule"][2048],
            payload["training_schedule"][0],
        )
    payload["training_order"] = copy.deepcopy(payload["training_schedule"])
    payload["training_order_sha256"] = prepare.canonical(payload["training_order"])
    payload["training_schedule_sha256"] = prepare.canonical(
        payload["training_schedule"]
    )
    redigest(payload)
    with pytest.raises(prepare.DataError, match="training order|replay prefix"):
        prepare.validate_payload(
            payload, original, original_order=duration["training_schedule"][:2048]
        )


def test_new_articles_are_disjoint_from_frozen_history() -> None:
    payload, _, _ = artifacts()
    historical = prepare.exposed_article_hashes(ROOT, HERE)
    new_rows = payload["cases"][2048:]
    assert len(historical) == 6612
    assert not ({row["article_sha256"] for row in new_rows} & historical)
    assert payload["exposed_article_hashes_sha256"] == prepare.canonical(
        sorted(historical)
    )
