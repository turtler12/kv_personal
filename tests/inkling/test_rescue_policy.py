import copy

import pytest

from scripts.inkling_quality import digest, freeze_manifest
from scripts.inkling_rescue_policy import combine_rescue, decisions_from_features
from scripts.inkling_score_candidate import plan_digest


def pin(plan):
    plan.pop("plan_sha256", None)
    plan["plan_sha256"] = plan_digest(plan)
    return plan


def inputs():
    items = [
        dict(id=str(i), doc=str(i), context="text", history=[], question="q", options=[], gold="a", meta={})
        for i in range(3)
    ]
    manifest = freeze_manifest({"task": items}, 3, 42, {"panel_policy": {"label": "development"}})
    originals, features = [], {}
    for item, length, mass in zip(manifest["items"], (2048, 8192, 40), (0.8, 0.4, None), strict=True):
        ids = list(range(12 + length + 1))
        originals.append(
            dict(
                uid=item["uid"],
                input_ids=ids,
                input_ids_sha256=digest(ids),
                mapped_context_tokens=length,
                native_head_tokens=12,
                native_suffix_tokens=1,
            )
        )
        features[item["uid"]] = dict(
            original_context_tokens=length,
            wide_attention_mass=mass,
            mini_salience_input_tokens=len(ids) if length >= 1024 else 0,
        )
    quality = dict(manifest=manifest, ledger={"items": originals})
    wide_jobs = []
    for original in originals:
        ids = original["input_ids"]
        end = 12 + original["mapped_context_tokens"] // 2
        actual = ids[:12] + [99] * 4 + ids[12:end] + ids[-1:]
        wide_jobs.append(
            dict(
                uid=original["uid"],
                boundary=dict(original, input_ids=actual, input_ids_sha256=digest(actual)),
                prefix_length=16,
                memory=dict(source_length=len(ids) - 1, native_evidence_spans=[[12, end]], bins=[[12, len(ids) - 1]]),
            )
        )
    wide_plan = pin(dict(items=wide_jobs, quality=quality))
    rescue = pin(dict(items=[dict(uid=originals[1]["uid"], boundary=originals[1], prefix_length=76)], quality=quality))
    interior = pin(
        dict(
            items=[dict(uid=originals[2]["uid"], boundary=dict(originals[2], native_head_tokens=20), prefix_length=25)],
            quality=quality,
        )
    )

    def response(original, plan, score=1):
        job = next(j for j in plan["items"] if j["uid"] == original["uid"])
        ids = job["boundary"]["input_ids"]
        return dict(
            uid=original["uid"],
            arm="mapped",
            status="ok",
            score_status="scored",
            score=score,
            manifest_sha256=manifest["manifest_sha256"],
            generation={"seed": 42},
            candidate_kind="cache_transfer",
            original_input_ids_sha256=original["input_ids_sha256"],
            actual_input_ids=ids,
            input_ids_sha256=digest(ids),
            source_plan_sha256=plan["plan_sha256"],
            changed_prompt=ids != original["input_ids"],
            runtime_attempt={"load_receipts": [{}], "identity": {"world": 1}},
            raw_response={"finish": "stop", "input_ids_sha256": digest(ids)},
        )

    paired = []
    for original in originals:
        mapped = response(original, wide_plan)
        native = dict(mapped, raw_response={"finish": "stop", "input_ids_sha256": original["input_ids_sha256"]})
        paired.append(
            dict(
                uid=original["uid"],
                answers={"small": dict(native, arm="small"), "big": dict(native, arm="big"), "mapped": mapped},
            )
        )
    alternatives = {
        "diffuse64token": {originals[1]["uid"]: response(originals[1], rescue)},
        "short_interior": {originals[2]["uid"]: response(originals[2], interior)},
    }
    freeze = dict(
        manifest_sha256=manifest["manifest_sha256"],
        confirmation_used=False,
        features=features,
        decisions={
            v: decisions_from_features(features, v) for v in ("hybrid_native_short", "all_transfer_short_interior")
        },
    )
    return manifest, paired, alternatives, [wide_plan, rescue, interior], freeze


def test_hybrid_keeps_fallback_separate_and_charges_full_long_routing():
    args = inputs()
    report, rows = combine_rescue(*args, "hybrid_native_short", "frozen")
    assert report["selected_components"] == {"wide_replay": 1, "diffuse64token": 1, "native_short_fallback": 1}
    assert report["genuine_transfer_n"] == 2 and report["native_fallback_n"] == 1
    assert report["token_work"]["mini_full_routing_input_tokens"] == 2048 + 8192 + 26
    rescue = report["per_component"]["diffuse64token"]
    assert rescue["token_work"]["mapped_cache_slots"] == 64
    assert rescue["token_work"]["target_total_native_prefill_tokens"] == 8192 + 13 - 64
    assert rescue["target_native_context_fraction"] == 8128 / 8192
    assert rows[2]["answers"]["mapped"]["candidate_kind"] == "native_full_prompt_fallback"
    assert not report["speed_claim"] and not report["confirmation_used"]


def test_all_transfer_uses_real_short_interior_source():
    args = inputs()
    report, rows = combine_rescue(*args, "all_transfer_short_interior", "frozen")
    assert report["genuine_transfer_n"] == 3 and report["native_fallback_n"] == 0
    short = rows[2]["answers"]["mapped"]
    assert short["source_plan_sha256"] == args[3][2]["plan_sha256"]
    assert short["policy_work"]["target_native_original_context_tokens"] == 35
    assert short["policy_work"]["mini_full_routing_input_tokens"] == 0


@pytest.mark.parametrize("damage", ["membership", "partial", "mapped_span", "prompt", "rank_receipts"])
def test_rejects_changed_membership_or_inauthentic_rescue(damage):
    args = copy.deepcopy(inputs())
    uid = next(iter(args[2]["diffuse64token"]))
    if damage == "membership":
        args[4]["decisions"]["hybrid_native_short"][uid] = "wide_replay"
    elif damage == "partial":
        args[2]["diffuse64token"].clear()
    elif damage == "mapped_span":
        plan = args[3][1]
        plan["items"][0]["prefix_length"] = 75
        pin(plan)
        args[2]["diffuse64token"][uid]["source_plan_sha256"] = plan["plan_sha256"]
    elif damage == "prompt":
        args[2]["diffuse64token"][uid]["actual_input_ids"] = [99]
    else:
        args[2]["diffuse64token"][uid]["runtime_attempt"]["load_receipts"] = []
    with pytest.raises(ValueError):
        combine_rescue(*args, "hybrid_native_short", "frozen")
