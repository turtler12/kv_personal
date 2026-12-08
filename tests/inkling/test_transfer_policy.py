import copy

import pytest

from scripts.inkling_quality import digest, freeze_manifest
from scripts.inkling_score_candidate import plan_digest
from scripts.inkling_transfer_policy import combine_transfers, policy_decisions, validate_dispatch


def freeze(value):
    value.pop("plan_sha256", None)
    return dict(value, plan_sha256=plan_digest(value))


def inputs():
    items = [
        dict(id=str(i), doc=str(i), context="text", history=[], question="q", options=[], gold="a", meta={})
        for i in range(3)
    ]
    manifest = freeze_manifest({"task": items}, 3, 42, {})
    boundaries = []
    original_jobs = []
    wide_jobs = []
    probes = {}
    for i, item in enumerate(manifest["items"]):
        uid = item["uid"]
        length = 2048 if i < 2 else 40
        ids = list(range(length + 3))
        boundary = dict(
            uid=uid,
            input_ids=ids,
            input_ids_sha256=digest(ids),
            native_head_tokens=2,
            mapped_context_tokens=length,
            native_suffix_tokens=1,
        )
        boundaries.append(boundary)
        job = dict(uid=uid, boundary=boundary, prefix_length=length + 2, generation={"seed": 42})
        original_jobs.append(job)
        memory = dict(source_length=length + 2, native_evidence_spans=[[2, 1026 if i < 2 else 32]])
        if i < 2:
            mass = 0.4 if i == 0 else 0.8
            probe = dict(
                original_ids_sha256=digest(ids), head=2, end=length + 2, chunk=1024, mass=[[mass, 1 - mass]] * 4
            )
            probes[uid] = probe
            memory["salience_sha256"] = digest(probe)
        wide_jobs.append(dict(job, prefix_length=3, memory=memory))
    quality = dict(manifest=manifest, ledger={"items": boundaries}, config={"arms": {"small": {"revision": "mini"}}})
    native = freeze(dict(items=original_jobs, quality=quality))
    wide = freeze(dict(items=wide_jobs, quality=quality, source_plan_sha256=native["plan_sha256"]))
    coverage_jobs = copy.deepcopy(wide_jobs)
    for i, j in enumerate(coverage_jobs[:2]):
        j["coverage"] = {"before": 0.4 if i == 0 else 0.8}
    coverage = freeze(dict(items=coverage_jobs, quality=quality, source_plan_sha256=native["plan_sha256"]))
    dispatch = dict(
        policy=dict(
            name="wide-or-original-position-repair-v1",
            minimum_length=1024,
            mass_threshold=0.6,
            coverage_plan_sha256=coverage["plan_sha256"],
            native_full_prompt_fallback=False,
        ),
        by_uid={
            j["uid"]: ("original_position_patch" if i == 0 else "wide_replay") for i, j in enumerate(original_jobs)
        },
    )
    probes = dict(plan_sha256=native["plan_sha256"], items=probes, source_revision="mini")
    return native, coverage, [wide], probes, dispatch


def test_dispatch_recomputes_actual_model_features_and_three_fixed_policies():
    features = validate_dispatch(*inputs())
    ordered = list(features)
    assert [features[u]["wide_attention_mass"] for u in ordered] == [0.4, 0.8, None]
    assert list(policy_decisions(features, "wide_patch").values()) == [
        "original_position_patch",
        "wide_replay",
        "wide_replay",
    ]
    assert list(policy_decisions(features, "wide_quarter").values()) == ["exact_quarter", "wide_replay", "wide_replay"]
    assert list(policy_decisions(features, "short_quarter_wide_patch").values()) == [
        "original_position_patch",
        "wide_replay",
        "exact_quarter",
    ]
    assert list(policy_decisions(features, "short_interior_wide_patch").values()) == [
        "original_position_patch",
        "wide_replay",
        "short_interior",
    ]


@pytest.mark.parametrize("failure", ["dispatch", "mass", "prompt"])
def test_reject_changed_dispatch_or_features(failure):
    values = list(inputs())
    native, coverage, wide, probes, dispatch = values
    uid = native["items"][0]["uid"]
    if failure == "dispatch":
        dispatch["by_uid"][uid] = "wide_replay"
    elif failure == "mass":
        coverage["items"][0]["coverage"]["before"] = 0.9
    else:
        probes["items"][uid]["original_ids_sha256"] = "foreign"
    with pytest.raises(ValueError):
        validate_dispatch(*values)


def test_union_preserves_authentic_source_and_charges_alternate_capture():
    values = inputs()
    native, coverage, wide_plans, probes, dispatch = values
    features = validate_dispatch(*values)
    wide_plan = wide_plans[0]
    repair = freeze(dict(items=[dict(j, prefix_length=10) for j in native["items"]], quality=native["quality"]))
    wide_rows = []
    repaired = {}
    for j in native["items"]:
        uid = j["uid"]
        b = j["boundary"]
        common = dict(
            uid=uid,
            status="ok",
            score_status="scored",
            score=1.0,
            manifest_sha256=native["quality"]["manifest"]["manifest_sha256"],
            generation={"seed": 42},
            candidate_kind="cache_transfer",
            original_input_ids_sha256=b["input_ids_sha256"],
            actual_input_ids=b["input_ids"],
            input_ids_sha256=b["input_ids_sha256"],
            runtime_attempt={"load_receipts": [{}], "identity": {"world": 1}},
            changed_prompt=False,
            native_input_tokens=20,
            raw_response={"finish": "stop"},
        )
        answers = {
            arm: dict(common, arm=arm, source_plan_sha256=wide_plan["plan_sha256"], variant="mapped_replay")
            for arm in ("small", "big", "mapped")
        }
        answers["mapped"]["score"] = 0
        wide_rows.append(dict(uid=uid, answers=answers))
        repaired[uid] = dict(common, arm="mapped", source_plan_sha256=repair["plan_sha256"], variant="mapped")
    report, rows = combine_transfers(
        native["quality"]["manifest"],
        wide_rows,
        {"original_position_patch": repaired},
        [wide_plan, repair],
        features,
        "wide_patch",
    )
    assert report["genuine_transfer_n"] == 3 and report["native_fallback_n"] == 0
    chosen = rows[0]["answers"]["mapped"]
    assert chosen["source_plan_sha256"] == repair["plan_sha256"]
    assert chosen["policy_work"]["mini_salience_input_tokens"] == 2051
    assert chosen["policy_work"]["alternate_prefix_capture_tokens"] == 10
    assert chosen["policy_work"]["donor_prefix_capture_tokens"] == 10
    assert chosen["variant"] == "mapped"
    repaired[chosen["uid"]]["actual_input_ids"] = [99]
    with pytest.raises(ValueError, match="authentic"):
        combine_transfers(
            native["quality"]["manifest"],
            wide_rows,
            {"original_position_patch": repaired},
            [wide_plan, repair],
            features,
            "wide_patch",
        )
