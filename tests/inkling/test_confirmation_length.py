import copy

import pytest
from test_confirmation_lexical import fixture as panel_fixture

from scripts.inkling_confirmation_length import SCOPE, TASKS, WINDOWS, specification, verify_length
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
from scripts.inkling_lexical_route import POLICY
from scripts.inkling_quality import digest


def fixture():
    _, _, deployment, _, attempts, quality = panel_fixture()
    jobs = []
    routes = {}
    members = {}
    for window in WINDOWS:
        for i, task in enumerate(TASKS):
            uid = f"{window}-{task}"
            ids = [i + window] * int(window * 0.91)
            pin = digest(ids)
            jobs.append(
                dict(
                    uid=uid,
                    source_task=task,
                    declared_window=window,
                    generation=dict(temperature=0, seed=42, max_tokens=128),
                    boundary=dict(input_ids=ids, input_ids_sha256=pin),
                )
            )
            c = attempts[2 * i + 1]
            routes[uid] = dict(
                route="transfer" if i != 1 else "native",
                reason="concentrated" if i != 1 else "diffuse",
                original_input_ids_sha256=pin,
                bounded_donor_ids_sha256=digest(c["selective"]["donor_input_ids"]),
                bounded_donor_tokens=len(c["selective"]["donor_input_ids"]),
                forced_receiver_ids_sha256=digest(c["actual_target_input_ids"]),
                forced_native_evidence_spans=[],
            )
    plan = dict(items=jobs, reference_data_excluded=True)
    plan["plan_sha256"] = digest(plan)
    frozen = dict(
        routes=routes,
        original_plan_sha256=plan["plan_sha256"],
        routing_policy=POLICY,
        donor_policy=quality["donor_policy"],
        checkpoint_sha256=CHECKPOINT_SHA256,
    )
    frozen["route_freeze_sha256"] = digest(frozen)
    index = dict(
        plan_sha256=plan["plan_sha256"],
        route_freeze_sha256=frozen["route_freeze_sha256"],
        specification=specification(),
    )
    members["runtime-only.json"] = dict(plan=plan, routes=frozen, index=index)
    members["quality-gate.json"] = dict(
        valid=True,
        generated_before_answers=True,
        approved_plan_sha256=plan["plan_sha256"],
        input_manifest_sha256="input",
    )
    request = dict(
        timing_window=65536,
        long_context_plan_sha256=plan["plan_sha256"],
        long_context_route_sha256=frozen["route_freeze_sha256"],
        long_context_input_manifest_sha256="input",
    )
    deployment = copy.deepcopy(deployment)
    deployment.update(scope=SCOPE, plan_sha256=plan["plan_sha256"], route_freeze_sha256=frozen["route_freeze_sha256"])
    deployment["small"]["hostname"] = "host"
    identity = digest([deployment["mini"], deployment["small"], CHECKPOINT_SHA256, quality["donor_policy"]])
    prefix = "profiles/65536/measurements/"
    members[prefix + "deployment.json"] = deployment
    standalone = copy.deepcopy(deployment["small"])
    standalone.update(deployment_sha256="native-deploy", settings=dict(enable_prefix_caching=False, enforce_eager=True))
    sp = "standalone/65536/small/measurements/"
    members[sp + "deployment.json"] = dict(deployment=standalone)
    pairs = []
    for i, j in enumerate(jobs[:3]):
        uid = j["uid"]
        b = j["boundary"]
        n, c = copy.deepcopy(attempts[2 * i : 2 * i + 2])
        n["terminal"]["native_prompt_tokens"] = len(b["input_ids"])
        if i == 1:
            c = copy.deepcopy(n)
            c.update(arm="routed", route=dict(route="native", reason="diffuse"), client_ttft_ms=90)
        else:
            c["selective"]["original_input_ids_sha256"] = b["input_ids_sha256"]
            c["memory"]["native_evidence_spans"] = []
            for receipt in c["terminal"]["load_receipts"]:
                receipt["identity"] = deployment["small"]["identity"]
        for row in (n, c):
            row.update(
                uid=uid,
                scope=SCOPE,
                measurement_kind="streamed_first_token",
                deployment_sha256=identity,
                prompt_tokens=len(b["input_ids"]),
                original_input_ids_sha256=b["input_ids_sha256"],
            )
            members[prefix + digest([uid, "timing", row["arm"]]) + ".json"] = row
        standalone_row = dict(
            scope=SCOPE,
            measurement_kind="timing",
            arm="native_small",
            status="ok",
            actual_input_ids=b["input_ids"],
            original_input_ids_sha256=b["input_ids_sha256"],
            identity=standalone["identity"],
            deployment_sha256="native-deploy",
            terminal=copy.deepcopy(n["terminal"]),
            token_ids=n["token_ids"],
            client_ttft_ms=120,
        )
        members[sp + digest([uid, "timing", "standalone-small"]) + ".json"] = standalone_row
        pairs.append(
            dict(
                uid=uid,
                route=routes[uid]["route"],
                original_input_ids_sha256=b["input_ids_sha256"],
                actual_prompt_tokens=len(b["input_ids"]),
                native_client_ttft_ms=n["client_ttft_ms"],
                routed_client_ttft_ms=c["client_ttft_ms"],
            )
        )
    members[prefix + "summary.json"] = dict(
        scope=SCOPE,
        plan_sha256=plan["plan_sha256"],
        route_freeze_sha256=frozen["route_freeze_sha256"],
        complete_pairs=3,
        pairs=pairs,
    )
    return members, request, quality


def test_length_claim_requires_real_transfers_and_reports_eager_baseline(monkeypatch):
    monkeypatch.setattr(
        "scripts.inkling_confirmation_length.verify_stock",
        lambda members, jobs, *args: ({u: 120.0 for u in jobs}, {"optimized": True}),
    )
    result = verify_length(*fixture())
    assert result["genuine_transfer_n"] == 2 and result["native_fallback_n"] == 1
    assert result["benefit_measured"] and not result["development_panel_speed_claim"]
    assert not result["standalone_optimized"] and not result["forced_transfer_used_for_qualification"]


@pytest.mark.parametrize(
    "damage", ["wrong_plan", "missing_family", "answer_as_timing", "forced_route", "missing_rank", "no_gain"]
)
def test_bad_length_qualification_fails_closed(damage, monkeypatch):
    monkeypatch.setattr(
        "scripts.inkling_confirmation_length.verify_stock",
        lambda members, jobs, *args: ({u: 120.0 for u in jobs}, {"optimized": True}),
    )
    members, request, quality = fixture()
    summary = members["profiles/65536/measurements/summary.json"]
    uid = summary["pairs"][0]["uid"]
    row = members["profiles/65536/measurements/" + digest([uid, "timing", "routed"]) + ".json"]
    if damage == "wrong_plan":
        request["long_context_plan_sha256"] = "foreign"
    elif damage == "missing_family":
        summary["pairs"].pop()
    elif damage == "answer_as_timing":
        row["measurement_kind"] = "full_answer_separate_from_timing"
    elif damage == "forced_route":
        row["arm"] = "forced-bounded-diagnostic"
    elif damage == "missing_rank":
        row["terminal"]["load_receipts"].pop()
    else:
        row["client_ttft_ms"] = 500
        summary["pairs"][0]["routed_client_ttft_ms"] = 500
    with pytest.raises(ValueError):
        verify_length(members, request, quality)


@pytest.mark.parametrize("count", [2, 3])
def test_stock_baseline_recomputes_native_metrics_and_rejects_changed_ids(monkeypatch, count):
    import gzip

    from scripts import inkling_vllm_native_timing as metrics
    from scripts.inkling_confirmation_length import IMAGE, SMALL_REVISION, verify_stock

    members, _, _ = fixture()
    plan = members["runtime-only.json"]["plan"]
    jobs = {j["uid"]: j for j in plan["items"] if j["declared_window"] == 65536}
    jobs = dict(list(jobs.items())[:count])
    proof = {"verified": True, "engine_prefill_ms": 4.0}
    monkeypatch.setattr(metrics, "configure_profile", lambda *_: None)
    monkeypatch.setattr(metrics, "metrics", lambda s: s)
    monkeypatch.setattr(metrics, "metric_evidence", lambda *_: proof)
    deployment = dict(
        revision=SMALL_REVISION,
        image=IMAGE,
        hostname="host",
        command=["--tensor-parallel-size", "8", "--max-num-seqs", "1", "--no-enable-prefix-caching"],
        download_metadata={"config": SMALL_REVISION},
    )
    prefix = "stock-small/65536/"
    members[prefix + "deployment.json"] = deployment
    rows = []
    for uid, j in jobs.items():
        b = j["boundary"]
        key = digest(uid)
        raw = dict(
            status="ok",
            uid=uid,
            item_id=uid,
            plan_sha256=plan["plan_sha256"],
            actual_input_ids=b["input_ids"],
            input_ids_sha256=b["input_ids_sha256"],
            original_input_ids_sha256=b["input_ids_sha256"],
            deployment_sha256=digest(deployment),
            usage=dict(prompt_tokens=len(b["input_ids"]), completion_tokens=1),
            first_token_ids=[5],
            metrics=proof,
            ttft_ms=120.0,
        )
        members[prefix + key + ".json"] = raw
        for phase in ("before", "after"):
            members[prefix + key + "." + phase + ".metrics.gz"] = gzip.compress(b"metrics")
        rows.append(
            dict(
                uid=uid,
                client_ttft_ms=120.0,
                engine_prefill_ms=4.0,
                engine_prefill_verified=True,
                original_input_ids_sha256=b["input_ids_sha256"],
                actual_prompt_tokens=len(b["input_ids"]),
            )
        )
    members[prefix + "summary.json"] = dict(
        plan_sha256=plan["plan_sha256"], n=count, rows=rows, total_client_ttft_ms=120.0 * count
    )
    clocks, _ = verify_stock(members, jobs, plan["plan_sha256"], 65536, "host", expected_count=count)
    assert len(clocks) == count and sum(clocks.values()) == 120.0 * count
    raw["actual_input_ids"] = [999]
    with pytest.raises(ValueError, match="full-compute"):
        verify_stock(members, jobs, plan["plan_sha256"], 65536, "host", expected_count=count)


def test_cannot_qualify_against_slow_native_when_optimized_native_is_faster(monkeypatch):
    monkeypatch.setattr(
        "scripts.inkling_confirmation_length.verify_stock",
        lambda members, jobs, *args: ({u: 10.0 for u in jobs}, {"optimized": True}),
    )
    with pytest.raises(ValueError, match="benefit"):
        verify_length(*fixture())
