import copy

import pytest

from scripts.inkling_bounded_service import combine_bounded, native_equivalent
from scripts.inkling_quality import digest, freeze_manifest
from scripts.inkling_score_candidate import plan_digest


def pin(plan):
    plan["plan_sha256"] = plan_digest(plan)
    return plan


def inputs():
    item = dict(id="long", doc="long", context="text", history=[], question="q", options=[], gold="a", meta={})
    manifest = freeze_manifest(
        {"task": [item, dict(item, id="short", doc="short")]}, 2, 42, {"panel_policy": {"label": "development"}}
    )
    originals = []
    for item, length in zip(manifest["items"], (1024, 40), strict=True):
        ids = list(range(length + 13))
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
    original = originals[0]
    uid = original["uid"]
    ids = original["input_ids"]
    donor = ids[:76] + ids[-1:]
    actual = ids[:12] + [99] * 32 + ids[100:500] + ids[-1:]
    policy = dict(full_donor_used=False, source_attention_used=False, donor_total_budget=2048, slots=32)
    selective = dict(
        policy=policy,
        donor_input_ids=donor,
        donor_input_ids_sha256=digest(donor),
        original_input_ids_sha256=digest(ids),
        donor_context=[12, 76],
        dropped_by_both_models=[[76, 100], [500, 1036]],
    )
    memory = dict(
        source_length=len(donor),
        source_ids_sha256=digest(donor),
        native_evidence_spans=[[100, 500]],
        bins=[[p, p + 2] for p in range(12, 76, 2)],
    )
    job = dict(
        uid=uid,
        selective=selective,
        memory=memory,
        boundary=dict(original, input_ids=actual),
        prefix_length=44,
        replay=dict(compressed_input_ids=ids[:12] + ids[100:500] + ids[-1:]),
    )
    quality = dict(manifest=manifest, ledger={"items": originals})
    longplan = pin(dict(items=[job], quality=quality))
    shortplan = pin(
        dict(
            items=[dict(uid=originals[1]["uid"], boundary=dict(originals[1], native_head_tokens=20), prefix_length=25)],
            quality=quality,
        )
    )
    paired = []
    for o in originals:
        common = dict(
            uid=o["uid"],
            manifest_sha256=manifest["manifest_sha256"],
            generation={"seed": 42},
            status="ok",
            score_status="scored",
            score=1,
            answer_raw="a",
            raw_response=dict(
                finish="stop",
                input_ids_sha256=o["input_ids_sha256"],
                packed_pilot_receipt=dict(uid=o["uid"], raw_generation={"token_ids": [1]}),
            ),
        )
        paired.append(dict(uid=o["uid"], answers={arm: dict(common, arm=arm) for arm in ("small", "big", "mapped")}))
    longrow = dict(
        paired[0]["answers"]["mapped"],
        candidate_kind="cache_transfer",
        original_input_ids_sha256=digest(ids),
        actual_input_ids=actual,
        input_ids_sha256=digest(actual),
        source_plan_sha256=longplan["plan_sha256"],
        runtime_attempt=dict(
            load_receipts=[{}],
            identity={"world": 1},
            mapping_receipt=dict(
                translation=dict(
                    selective=selective,
                    source_input_ids_sha256=digest(donor),
                    source_total_forward_tokens=len(donor),
                    source_full_original_context_forwarded=False,
                    source_future_lookahead=False,
                )
            ),
        ),
    )
    shortrow = dict(
        paired[1]["answers"]["mapped"],
        candidate_kind="cache_transfer",
        original_input_ids_sha256=originals[1]["input_ids_sha256"],
        actual_input_ids=originals[1]["input_ids"],
        input_ids_sha256=originals[1]["input_ids_sha256"],
        source_plan_sha256=shortplan["plan_sha256"],
        runtime_attempt=dict(load_receipts=[{}], identity={"world": 1}),
    )
    frozen = dict(
        manifest_sha256=manifest["manifest_sha256"],
        initial_long4=[uid],
        expansion_long28=[],
        short32=[originals[1]["uid"]],
        selective_policy=policy,
        original_context_tokens={o["uid"]: o["mapped_context_tokens"] for o in originals},
        decisions={
            v: {
                uid: "selective_long",
                originals[1]["uid"]: "native_short_fallback" if v == "hybrid_native_short" else "short_interior",
            }
            for v in ("hybrid_native_short", "all_transfer_short_interior")
        },
    )
    return manifest, paired, {uid: longrow}, {shortrow["uid"]: shortrow}, [longplan, shortplan], frozen


def test_bounded_service_charges_actual_selective_inputs_and_no_full_routing():
    report, rows = combine_bounded(*inputs(), "hybrid_native_short", "frozen")
    assert report["native_fallback_n"] == 1 and report["genuine_transfer_n"] == 1
    assert report["token_work"]["mini_full_routing_input_tokens"] == 0
    assert report["token_work"]["mini_selected_capture_input_tokens"] == 77
    assert report["per_component"]["selective_long"]["token_work"]["target_total_native_prefill_tokens"] == 413
    assert rows[1]["answers"]["mapped"]["candidate_kind"] == "native_full_prompt_fallback"


def test_all_transfer_uses_real_short_answer_and_its_prefix_capture():
    report, rows = combine_bounded(*inputs(), "all_transfer_short_interior", "frozen")
    assert report["native_fallback_n"] == 0 and report["genuine_transfer_n"] == 2
    assert report["token_work"]["mini_selected_capture_input_tokens"] == 77 + 25
    assert rows[1]["answers"]["mapped"]["policy_work"]["target_native_original_context_tokens"] == 35


@pytest.mark.parametrize("damage", ["missing", "full_donor", "capture_count", "rank_receipts"])
def test_rejects_incomplete_or_nonbounded_sources(damage):
    args = copy.deepcopy(inputs())
    row = next(iter(args[2].values()))
    if damage == "missing":
        args[2].clear()
    elif damage == "full_donor":
        row["runtime_attempt"]["mapping_receipt"]["translation"]["source_full_original_context_forwarded"] = True
    elif damage == "capture_count":
        row["runtime_attempt"]["mapping_receipt"]["translation"]["source_total_forward_tokens"] = 8192
    else:
        row["runtime_attempt"]["load_receipts"] = []
    with pytest.raises(ValueError):
        combine_bounded(*args, "hybrid_native_short", "frozen")


def test_native_export_equivalence_requires_identical_raw_request():
    a = inputs()[1][0]["answers"]["big"]
    b = copy.deepcopy(a)
    b["runtime_attempt"] = dict(b["raw_response"].pop("packed_pilot_receipt"), response={"text": "a"})
    assert native_equivalent(a, b)
    b["runtime_attempt"]["raw_generation"]["token_ids"] = [2]
    assert not native_equivalent(a, b)
