import copy

import pytest

from scripts.inkling_confirmation_score import pair_confirmation
from scripts.inkling_quality import digest


def fixture():
    from test_bounded_service import inputs

    manifest, paired, mapped, _, plans, freeze = copy.deepcopy(inputs())
    manifest["provenance"]["panel_policy"]["label"] = "confirmation"
    manifest["manifest_sha256"] = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    originals = plans[0]["quality"]["ledger"]["items"]
    index = {r["uid"]: r for r in originals}
    for row in paired:
        for a in row["answers"].values():
            a.update(
                manifest_sha256=manifest["manifest_sha256"], input_ids_sha256=index[row["uid"]]["input_ids_sha256"]
            )
    candidate = plans[0]
    candidate["quality"]["manifest"] = manifest
    candidate["source_plan_sha256"] = "native"
    native = dict(
        quality=candidate["quality"], items=[dict(uid=o["uid"], boundary=o) for o in originals], plan_sha256="native"
    )
    for row in mapped.values():
        row["manifest_sha256"] = manifest["manifest_sha256"]
        row["runtime_attempt"]["load_receipts"] = [dict(rank=i, prefill_complete=True) for i in range(8)]
        row["runtime_attempt"]["mapping_receipt"]["translation"]["mapper_sha256"] = "mapper"
    release = dict(
        quality_qualified=True,
        speed_qualified=True,
        sealed_manifest_sha256=manifest["manifest_sha256"],
        mapper_sha256="mapper",
        donor_policy=freeze["selective_policy"],
        freeze_sha256="f" * 64,
        timing_qualification={"median_speedup": 2},
    )
    return (
        native,
        candidate,
        [r["answers"]["small"] for r in paired],
        [r["answers"]["big"] for r in paired],
        list(mapped.values()),
        release,
    )


def test_confirmation_pairs_only_released_cases_and_labels_native_fallback():
    args = fixture()
    summary, paired = pair_confirmation(*args, expected_manifest=args[0]["quality"]["manifest"]["manifest_sha256"])
    assert summary["panel"] == "sealed_confirmation" and summary["once_only"]
    assert summary["genuine_transfer_requests"] == 1 and summary["native_fallback_n"] == 1
    assert paired[1]["answers"]["mapped"]["candidate_kind"] == "native_full_prompt_fallback"
    assert paired[0]["answers"]["mapped"]["candidate_kind"] == "cache_transfer"


@pytest.mark.parametrize(
    "failure", ["unreleased", "missing", "duplicate", "wrong_mapper", "wrong_native_ids", "development"]
)
def test_confirmation_rejects_wrong_or_incomplete_evidence(failure):
    args = fixture()
    expected = args[0]["quality"]["manifest"]["manifest_sha256"]
    if failure == "unreleased":
        args[5]["speed_qualified"] = False
    elif failure == "missing":
        args[4].clear()
    elif failure == "duplicate":
        args[2].append(copy.deepcopy(args[2][0]))
    elif failure == "wrong_mapper":
        args[5]["mapper_sha256"] = "other"
    elif failure == "wrong_native_ids":
        args[3][0]["input_ids_sha256"] = "other"
    else:
        manifest = args[0]["quality"]["manifest"]
        manifest["provenance"]["panel_policy"]["label"] = "development"
        manifest["manifest_sha256"] = digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
        expected = manifest["manifest_sha256"]
    with pytest.raises(ValueError):
        pair_confirmation(*args, expected_manifest=expected)
