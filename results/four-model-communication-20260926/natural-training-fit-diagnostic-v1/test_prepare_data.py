from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
for name in ("prepare_base", "prepare_data"):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
prepare = sys.modules["prepare_data"]


def payload() -> dict:
    return json.loads((HERE / "cases-v1.json").read_text())


def test_frozen_payload_is_fresh_balanced_and_cyclic() -> None:
    value = payload()
    prepare.validate_payload(value)
    cases = value["cases"]
    assert len(cases) == 16 == len({row["id"] for row in cases})
    assert len({row["article_sha256"] for row in cases}) == 16
    assert [(row["prefix_bucket"], row["phi_prefix_half"]) for row in cases] == [
        (prepare.BUCKETS[0][0], 1), (prepare.BUCKETS[1][0], 1),
        (prepare.BUCKETS[0][0], 2), (prepare.BUCKETS[1][0], 2)] * 4
    assert [row["case_id"] for row in value["schedule"][:16]] * 32 == [
        row["case_id"] for row in value["schedule"]]
    assert value["heldout_claimed"] is False


@pytest.mark.parametrize("mutation", ["article", "order", "schedule", "donor", "split"])
def test_payload_mutations_fail_closed(mutation: str) -> None:
    value = payload()
    if mutation == "article":
        value["cases"][1]["article_sha256"] = value["cases"][0]["article_sha256"]
    elif mutation == "order":
        value["cases"][0], value["cases"][1] = value["cases"][1], value["cases"][0]
    elif mutation == "schedule":
        value["schedule"][16]["case_id"] = value["schedule"][1]["case_id"]
    elif mutation == "donor":
        value["wrong_source_ids"][value["case_ids"][0]] = value["case_ids"][0]
    else:
        value["cases"][0]["study_split"] = "validation"
    body = copy.deepcopy(value)
    body.pop("payload_sha256")
    value["payload_sha256"] = prepare.canonical(body)
    with pytest.raises(prepare.DataError):
        prepare.validate_payload(value)


def test_exposure_validator_rejects_selected_article() -> None:
    value = payload()
    with pytest.raises(prepare.DataError, match="novelty"):
        prepare.validate_payload(value, exposed={value["cases"][0]["article_sha256"]})
