import copy

import pytest

from scripts.inkling_quality import digest, freeze_manifest
from scripts.inkling_routing_quality import route_development


def inputs():
    item = dict(id="one", doc="doc", context="text", history=[], question="q", options=[], gold="a", meta={})
    manifest = freeze_manifest(
        {"short": [item], "long": [dict(item, id="two", doc="other")]},
        2,
        42,
        {"panel_policy": {"label": "development"}},
    )
    paired = []
    for item in manifest["items"]:
        answers = {}
        for arm in ("small", "big", "mapped"):
            answers[arm] = dict(
                uid=item["uid"],
                arm=arm,
                status="ok",
                score_status="scored",
                score=0 if arm == "mapped" and item["eval_id"] == "long" else 1,
                manifest_sha256=manifest["manifest_sha256"],
                generation={"seed": 42},
                prompt_tokens=900 if item["eval_id"] == "long" else 100,
                candidate_kind="cache_transfer",
                variant="mapped_replay",
                source_plan_sha256="candidate",
            )
        paired.append(dict(uid=item["uid"], question="q", gold="a", answers=answers, flags=[]))
    policy = dict(
        manifest_sha256=manifest["manifest_sha256"],
        candidate_variant="mapped_replay",
        candidate_source_plan_sha256=["candidate"],
        by_eval={"short": "transfer", "long": "native_fallback"},
    )
    return manifest, paired, policy


def test_fallback_separates_quality_and_case_vs_token_coverage():
    report, rows = route_development(*inputs())
    assert report["native_fallback_case_fraction"] == 0.5
    assert report["native_fallback_prompt_token_fraction"] == 0.9
    assert report["genuine_transfer_quality"]["n"] == 1
    assert report["hybrid_service_quality"]["macro_mean_score"]["mapped"] == 1
    assert not report["latency_evaluated"] and not report["near_target_claim"]
    assert {r["execution_mode"] for r in rows} == {"native_fallback", "transfer"}


def test_routing_decisions_do_not_depend_on_answer_scores():
    manifest, paired, policy = inputs()
    _, before = route_development(manifest, paired, policy)
    altered = copy.deepcopy(paired)
    for row in altered:
        row["answers"]["mapped"]["score"] = 1 - row["answers"]["mapped"]["score"]
    _, after = route_development(manifest, altered, policy)
    assert [r["execution_mode"] for r in before] == [r["execution_mode"] for r in after]


@pytest.mark.parametrize("failure", ["partial", "unscored", "different_candidate", "nontransfer"])
def test_reject_partial_or_mislabelled_routing_sources(failure):
    manifest, paired, policy = inputs()
    if failure == "partial":
        paired.pop()
    elif failure == "unscored":
        paired[0]["answers"]["mapped"]["score_status"] = "pending"
    elif failure == "different_candidate":
        policy["candidate_source_plan_sha256"] = ["other"]
    else:
        paired[0]["answers"]["mapped"]["candidate_kind"] = "evidence_only_control"
    with pytest.raises(ValueError):
        route_development(manifest, paired, policy)


def test_confirmation_is_rejected_even_with_a_valid_manifest():
    manifest, paired, policy = inputs()
    manifest["provenance"]["panel_policy"]["label"] = "confirmation"
    manifest["manifest_sha256"] = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    with pytest.raises(ValueError, match="confirmation is sealed"):
        route_development(manifest, paired, policy)
