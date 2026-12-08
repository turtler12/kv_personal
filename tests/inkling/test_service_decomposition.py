import copy

import pytest
from test_bounded_service import inputs, pin

from scripts.inkling_bounded_service import combine_bounded
from scripts.inkling_service_decomposition import bucket, decompose


def fixture(variant="hybrid_native_short"):
    args = inputs()
    _, paired = combine_bounded(*args, variant, "f" * 64)
    native = pin(
        dict(
            quality=args[4][0]["quality"],
            items=[dict(uid=b["uid"], boundary=b) for b in args[4][0]["quality"]["ledger"]["items"]],
        )
    )
    return native, paired


def test_native_fallback_is_separate_and_has_zero_donor_cost():
    native, rows = fixture()
    report, fallback, transfer = decompose(native, rows)
    assert len(fallback) == len(transfer) == 1
    assert report["decomposition"]["genuine_transfer_case_fraction"] == 0.5
    bins = report["by_original_length"]["original_context_tokens"]
    assert bins["0-1023"]["native_fallback_n"] == 1
    assert bins["0-1023"]["token_work"]["mini_selected_capture_input_tokens"] == 0
    assert bins["1024-4095"]["genuine_transfer_n"] == 1
    assert report["measured_latency_claim"] is False


def test_all_transfer_short_interior_is_a_distinct_service():
    native, rows = fixture("all_transfer_short_interior")
    report, fallback, transfer = decompose(native, rows)
    assert not fallback and len(transfer) == 2
    assert report["decomposition"]["native_fallback_n"] == 0


@pytest.mark.parametrize("damage", ["fallback_cost", "fallback_answer", "unbounded_source", "mixed_policy", "missing"])
def test_invalid_or_mixed_sources_fail(damage):
    native, rows = copy.deepcopy(fixture())
    if damage == "fallback_cost":
        rows[1]["answers"]["mapped"]["policy_work"]["mini_selected_capture_input_tokens"] = 1
    elif damage == "fallback_answer":
        rows[1]["answers"]["mapped"]["answer_raw"] = "different"
    elif damage == "unbounded_source":
        rows[0]["answers"]["mapped"]["runtime_attempt"]["mapping_receipt"]["translation"][
            "source_total_forward_tokens"
        ] = 8192
    elif damage == "mixed_policy":
        rows[1]["answers"]["mapped"]["policy_variant"] = "bounded_all_transfer_short_interior"
    else:
        rows.pop()
    with pytest.raises(ValueError):
        decompose(native, rows)


def test_length_edges_are_explicit():
    assert bucket(1023) == "0-1023" and bucket(1024) == "1024-4095"
    assert bucket(1048576) == "1048576+"


def lexical_fixture(transfer):
    from scripts.inkling_lexical_route import POLICY, route

    args = inputs()
    plan = args[4][0]
    job = plan["items"][0]
    selective = job["selective"]
    selective["small_native_evidence_spans"] = [[100, 500]]
    selective["evidence_ranking"] = [
        {"range": [12, 100], "score": 0.0 if transfer else 1.0},
        {"range": [100, 500], "score": 1.0},
        {"range": [500, 1036], "score": 0.0 if transfer else 1.0},
    ]
    plan.pop("plan_sha256")
    pin(plan)
    args[2][job["uid"]]["source_plan_sha256"] = plan["plan_sha256"]
    _, paired = combine_bounded(*args, "hybrid_native_short", "f" * 64)
    native = pin(
        dict(
            quality=plan["quality"], items=[dict(uid=b["uid"], boundary=b) for b in plan["quality"]["ledger"]["items"]]
        )
    )
    routes = {}
    for j in native["items"]:
        b = j["boundary"]
        h = b["native_head_tokens"]
        end = h + b["mapped_context_tokens"]
        result = (
            route(selective["evidence_ranking"], selective["small_native_evidence_spans"], h, end)
            if b["mapped_context_tokens"] >= 1024
            else route([], [], h, end)
        )
        routes[j["uid"]] = dict(result, input_tokens=len(b["input_ids"]), original_sha256=b["input_ids_sha256"])
    frozen = dict(
        policy=POLICY,
        original_plan_sha256=native["plan_sha256"],
        source_plan_sha256=[plan["plan_sha256"]],
        routes=routes,
    )
    return native, paired, frozen, [plan]


@pytest.mark.parametrize("transfer", [True, False])
def test_frozen_lexical_service_keeps_actual_fallbacks_and_discarded_candidate(transfer):
    from scripts.inkling_service_decomposition import apply_lexical_route

    args = lexical_fixture(transfer)
    report, paired, fallback, genuine = apply_lexical_route(*args, "e" * 64)
    assert len(genuine) == int(transfer) and len(fallback) == 2 - int(transfer)
    assert paired[0]["unconditional_bounded_response"] == args[1][0]["answers"]["mapped"]
    assert report["policy_variant"] == "bounded_lexical_native_fallback"
    if not transfer:
        assert report["decomposition"]["token_work"]["mini_selected_capture_input_tokens"] == 0
        assert paired[0]["answers"]["mapped"]["selected_component"] == "native_diffuse_fallback"


def test_lexical_routes_cannot_be_changed_to_match_answers():
    from scripts.inkling_service_decomposition import apply_lexical_route

    args = lexical_fixture(True)
    args[2]["routes"][args[1][0]["uid"]]["route"] = "native"
    with pytest.raises(ValueError, match="route changed"):
        apply_lexical_route(*args, "e" * 64)
