from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("extension_replay_summary", ROOT / "evaluate_replay.py")
assert spec is not None and spec.loader is not None
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


def evidence():
    prior = ROOT.parent / "olmo-granite-train-replay-v1"
    selection = json.loads((prior / "data-freeze-v1/selection-v1.json").read_text())
    rows = [json.loads(line) for line in (
        prior / "retrieved-replay-v1/run-v1/replay/endpoint-measurements.jsonl"
    ).read_text().splitlines()]
    return rows, deepcopy(rows), selection


def test_accepted_historical_rows_pair_to_zero_without_encounter_substitution():
    old, new, selection = evidence()
    output = subject.summarize(old, new, selection)
    assert output["classification"] == "EXTENSION_TRAIN_REPLAY_COMPLETE_UNQUALIFIED"
    short = output["by_bucket"]["approximately-256"]
    assert short["means"]["endpoint_02048"]["kl"] == pytest.approx(0.5375177282840014)
    for bucket in output["by_bucket"].values():
        assert bucket["cases"] == 32
        assert bucket["mean_new_minus_old"] == {"kl": 0, "nll_delta": 0}
        assert bucket["paired_counts"]["kl"] == {"strictly_lower": 0, "equal": 32, "strictly_higher": 0}
    for bucket in output["by_bucket_and_order_quartile"].values():
        assert [v["cases"] for v in bucket.values()] == [8, 8, 8, 8]
    assert all(output[k] is False for k in subject.FLAGS)


def test_worse_new_endpoint_is_described_and_never_promoted():
    old, new, selection = evidence()
    for row in new:
        arm = row["arms"]["mapped_correct_source"]
        arm["kl"] += 0.125
        arm["nll_delta"] += 0.25
    output = subject.summarize(old, new, selection)
    for bucket in output["by_bucket"].values():
        assert bucket["mean_new_minus_old"] == pytest.approx({"kl": 0.125, "nll_delta": 0.25})
        assert bucket["paired_counts"]["kl"]["strictly_higher"] == 32
    assert output["classification"] == subject.CLASSIFICATION
    assert output["winner_selected"] is False


def test_old_rows_are_not_mutated():
    old, new, selection = evidence()
    original = deepcopy(old)
    subject.summarize(old, new, selection)
    assert old == original


@pytest.mark.parametrize("failure", [
    "case_order", "article", "target", "parity", "missing_arm", "nan",
    "negative_kl", "boolean_metric", "qualification", "denominator", "quartile",
])
def test_invalid_pairs_fail_closed(failure):
    old, new, selection = evidence()
    if failure == "case_order":
        new[0], new[1] = new[1], new[0]
    elif failure == "article":
        new[0]["article_sha256"] = "wrong"
    elif failure == "target":
        # A consistent new-row token change must still fail the cross-endpoint pairing.
        for arm in new[0]["arms"].values():
            arm["evidence"]["suffix_proof"]["target_ids"][0] += 1
    elif failure == "parity":
        new[0]["parity"]["argmax_matches"] = 63
    elif failure == "missing_arm":
        del new[0]["arms"]["physical_source_zero"]
    elif failure == "nan":
        new[0]["arms"]["mapped_correct_source"]["kl"] = float("nan")
    elif failure == "negative_kl":
        new[0]["arms"]["mapped_correct_source"]["kl"] = -0.1
    elif failure == "boolean_metric":
        new[0]["arms"]["mapped_correct_source"]["kl"] = False
    elif failure == "qualification":
        new[0]["route_qualified"] = True
    elif failure == "denominator":
        new.pop()
    elif failure == "quartile":
        selection["records"][0]["order_quartile"] = 2
        old[0]["selection"]["order_quartile"] = 2
        new[0]["selection"]["order_quartile"] = 2
    with pytest.raises(ValueError):
        subject.summarize(old, new, selection)


def test_measurement_path_and_binding_are_checked(tmp_path):
    path = tmp_path / "measurements.jsonl"
    path.write_text("{}\n")
    bound = subject.binding(path)
    with pytest.raises(ValueError, match="missing or ambiguous"):
        subject.evidence_rows(tmp_path, {"files": {}}, bound)
    with pytest.raises(ValueError, match="escaped"):
        subject.evidence_rows(tmp_path / "nested", {"files": {"../x-measurements.jsonl": bound}}, bound)


def test_symbolic_evidence_is_rejected(tmp_path):
    target = tmp_path / "target.json"
    target.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        subject.read(link)
