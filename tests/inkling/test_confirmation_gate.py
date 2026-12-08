import pytest

from scripts.inkling_confirmation_gate import PIN_FIELDS, freeze_decision
from scripts.inkling_quality import freeze_manifest


def inputs():
    items = [
        dict(id=str(i), doc=str(i), context="c", history=[], question="q", options=[], gold="a", meta={})
        for i in range(64)
    ]
    manifest = freeze_manifest({"task": items}, 64, 42, {"panel_policy": {"label": "development"}})
    paired = []
    for item in manifest["items"]:
        answers = {
            arm: dict(
                uid=item["uid"],
                arm=arm,
                score=1.0,
                score_status="scored",
                status="ok",
                source_plan_sha256="candidate",
                variant="mapped",
                candidate_kind="cache_transfer",
            )
            for arm in ("small", "big", "mapped")
        }
        paired.append(dict(uid=item["uid"], answers=answers))
    decision = {field: "a" * 64 for field in PIN_FIELDS}
    decision.update(
        manifest_sha256=manifest["manifest_sha256"],
        candidate_label="candidate",
        candidate_source_plan_sha256=["candidate"],
        candidate_variant="mapped",
        runtime_commit="a" * 40,
        inference_spec={"native_replay_fraction": 0.75},
    )
    receipt = {"readback_verified": True, "files": {"paired.jsonl": "paired-sha"}}
    return manifest, paired, decision, receipt, "paired-sha"


def test_qualifying_freeze_contains_only_preexisting_sealed_hashes():
    result = freeze_decision(*inputs())
    assert result["sealed_payloads_read"] is False
    assert result["confirmation_queried"] is False
    assert result["once_only"] and not result["speed_qualified"]
    assert result["development_qualification"]["native_small_full_credit_retained"] == 1


@pytest.mark.parametrize("failure", ["partial", "gap", "retention", "pending", "missing_pin", "wrong_receipt"])
def test_confirmation_gate_fails_closed(failure):
    args = list(inputs())
    manifest, paired, decision, receipt, _ = args
    if failure == "partial":
        paired.pop()
    elif failure == "gap":
        for row in paired[:3]:
            row["answers"]["mapped"]["score"] = 0
    elif failure == "retention":
        for row in paired[32:]:
            row["answers"]["big"]["score"] = 0
            row["answers"]["mapped"]["score"] = 0
        for row in paired[:2]:
            row["answers"]["mapped"]["score"] = 0
        for row in paired[32:34]:
            row["answers"]["mapped"]["score"] = 1
    elif failure == "pending":
        paired[0]["answers"]["mapped"]["score_status"] = "pending"
    elif failure == "missing_pin":
        decision.pop(PIN_FIELDS[0])
    else:
        receipt["readback_verified"] = False
    with pytest.raises(ValueError):
        freeze_decision(*args)
