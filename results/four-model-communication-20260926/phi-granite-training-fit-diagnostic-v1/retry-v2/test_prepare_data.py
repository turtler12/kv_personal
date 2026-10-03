from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
for name in ("prepare_data",):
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
    assert [(row["prefix_bucket"], row["granite_prefix_half"]) for row in cases] == [
        (prepare.BUCKETS[0][0], 1), (prepare.BUCKETS[1][0], 1),
        (prepare.BUCKETS[0][0], 2), (prepare.BUCKETS[1][0], 2)] * 4
    assert [row["case_id"] for row in value["schedule"][:16]] * 32 == [
        row["case_id"] for row in value["schedule"]]
    assert value["heldout_claimed"] is False
    assert value["edge"] == {"source": "phi3", "target": "granite"}
    assert value["inventory"]["training"] == {"count": 16, "per_bucket": 8,
        "per_bucket_granite_prefix_half": 4, "source_partition": "train"}
    assert all(row["source_capture_declaration"]["expected_source_shape"]
               == [32, row["render_checks"]["phi3"]["prefix_tokens"], 6144]
               for row in cases)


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


def test_selected_articles_exclude_original_edge_and_qwen_fit_cohorts() -> None:
    selected = {row["article_sha256"] for row in payload()["cases"]}
    prior_paths = [HERE.parent.parent / "phi-granite-natural-pilot-v1/cases-v1.json",
                   HERE.parent.parent / "natural-training-fit-diagnostic-v1/cases-v1.json"]
    prior = {row["article_sha256"] for path in prior_paths
             for row in json.loads(path.read_text())["cases"]}
    assert selected.isdisjoint(prior)


def test_h100_training_and_evaluation_acceptances_are_bound() -> None:
    value = payload()
    by_name = {Path(row["path"]).name: row for row in value["historical_bindings"]}
    assert by_name["training-completion-independent-acceptance-v1.json"]["sha256"] == (
        "d6d21eca7dccff5e41060936666488086b514823c576054868a9c479ae76eb50")
    assert by_name["completion-independent-acceptance-v1.json"]["sha256"] == (
        "13a341749330fbe7a444bd60770014b6c95f45235173eed618448b7e467837e0")
