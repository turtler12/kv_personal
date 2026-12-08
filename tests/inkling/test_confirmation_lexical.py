import copy
import statistics

import pytest
from test_confirmation_release import timing

from scripts import inkling_confirmation_lexical as lexical
from scripts import inkling_confirmation_run as common
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
from scripts.inkling_lexical_route import POLICY
from scripts.inkling_quality import digest


def fixture():
    original, _, raw, quality = timing()
    deployment = dict(
        original,
        scope=lexical.SCOPE,
        policy=POLICY,
        plan_sha256="plan",
        frozen_route_sha256=lexical.FROZEN,
        mapper_sha256=CHECKPOINT_SHA256,
    )
    deployment["mini"]["identity"]["world"] = 4
    identity = digest([deployment["mini"], deployment["small"], CHECKPOINT_SHA256, quality["donor_policy"]])
    native = dict(plan_sha256="plan", items=[])
    frozen = {"routes": {}}
    attempts = []
    pairs = []
    quality["source_jobs"] = {}
    for i in range(64):
        uid = f"case-{i}"
        ids = list(range(i * 3000, i * 3000 + (2000 if i < 32 else 100)))
        n = copy.deepcopy(raw[0])
        n.update(
            uid=uid,
            prompt_tokens=len(ids),
            original_input_ids_sha256=digest(ids),
            scope=lexical.SCOPE,
            actual_donor_tokens=0,
            route={"route": "control", "reason": "native-control"},
        )
        n["terminal"]["native_prompt_tokens"] = len(ids)
        decision = dict(
            route="transfer" if i < 22 else "native",
            reason="concentrated" if i < 22 else "diffuse" if i < 32 else "short",
        )
        frozen["routes"][uid] = dict(decision)
        native["items"].append(dict(uid=uid, boundary=dict(input_ids=ids, input_ids_sha256=digest(ids))))
        if i < 22:
            c = copy.deepcopy(raw[1])
            c.update(uid=uid, prompt_tokens=len(ids), original_input_ids_sha256=digest(ids), actual_donor_tokens=80)
            c["selective"]["original_input_ids_sha256"] = digest(ids)
            c["memory"] = {"bins": [[0, 80]]}
            quality["source_jobs"][uid] = copy.deepcopy(
                dict(selective=c["selective"], boundary={"input_ids": c["actual_target_input_ids"]}, memory=c["memory"])
            )
        else:
            c = copy.deepcopy(n)
            c["client_ttft_ms"] = 110
        c.update(arm="routed", scope=lexical.SCOPE, route=decision, lexical_routing_ms=1)
        n["deployment_sha256"] = c["deployment_sha256"] = identity
        if i < 22:
            proof = c["capture"]["actual_qkv_proofs"][0]
            c["capture"]["actual_qkv_proofs"] = [dict(copy.deepcopy(proof), rank=rank) for rank in range(4)]
        attempts.extend([n, c])
        pairs.append(
            dict(
                uid=uid,
                tokens=len(ids),
                route=decision["route"],
                native_ms=100,
                routed_ms=c["client_ttft_ms"],
                donor_tokens=c["actual_donor_tokens"],
            )
        )

    def stats(values):
        n = sum(v["native_ms"] for v in values)
        r = sum(v["routed_ms"] for v in values)
        return dict(
            n=len(values),
            input_tokens=sum(v["tokens"] for v in values),
            native_ms=n,
            routed_ms=r,
            ratio_of_total_elapsed=n / r,
            median_paired_speedup=statistics.median(v["native_ms"] / v["routed_ms"] for v in values),
        )

    summary = dict(
        scope=lexical.SCOPE,
        policy=POLICY,
        pairs=pairs,
        complete_pairs=64,
        overall=stats(pairs),
        by_route={mode: stats([v for v in pairs if v["route"] == mode]) for mode in ["transfer", "native"]},
    )
    return native, frozen, deployment, summary, attempts, quality


def test_full_panel_gate_measures_real_routes_and_does_not_require_fallback_median_gain():
    result = lexical.verify_panel(*fixture())
    assert result["overall"]["ratio_of_total_elapsed"] > 1
    assert result["overall"]["median_paired_speedup"] < 1
    assert result["by_route"]["transfer"]["n"] == 22 and result["by_route"]["native"]["n"] == 42


@pytest.mark.parametrize(
    "damage",
    [
        "missing_pair",
        "wrong_scope",
        "missing_rank",
        "hidden_fallback_donor",
        "changed_route",
        "wrong_donor",
        "false_summary",
    ],
)
def test_bad_actual_panel_evidence_rejected(damage):
    args = fixture()
    n, frozen, deployment, summary, attempts, quality = args
    if damage == "missing_pair":
        attempts.pop()
    elif damage == "wrong_scope":
        deployment["scope"] = "another"
    elif damage == "missing_rank":
        attempts[1]["terminal"]["load_receipts"].pop()
    elif damage == "hidden_fallback_donor":
        attempts[-1]["actual_donor_tokens"] = 1
    elif damage == "changed_route":
        attempts[1]["route"]["route"] = "native"
    elif damage == "wrong_donor":
        quality["source_jobs"]["case-0"]["selective"]["donor_input_ids"] = [999]
    else:
        summary["overall"]["ratio_of_total_elapsed"] = 10
    with pytest.raises(ValueError):
        lexical.verify_panel(*args)


@pytest.mark.parametrize("first", ["legacy", "lexical"])
def test_both_runners_share_one_atomic_release_guard(tmp_path, monkeypatch, first):
    legacy = common.Runner(tmp_path / "legacy", {})
    modern = lexical.LexicalRunner(tmp_path / "lexical", {})
    monkeypatch.setattr(lexical, "GLOBAL_RELEASE", tmp_path / "legacy/release-intent.json")
    monkeypatch.setattr(lexical, "publish_file", lambda *_: None)
    monkeypatch.setattr(common, "publish_file", lambda *_: None)
    runners = [legacy, modern] if first == "legacy" else [modern, legacy]
    runners[0].claim_release({"freeze_sha256": "a" * 64})
    with pytest.raises(FileExistsError):
        runners[1].claim_release({"freeze_sha256": "b" * 64})


def test_optimized_standalone_archive_requires_all_original_native_compute(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import io
    import json
    import tarfile

    from scripts import inkling_vllm_native_timing as metrics

    native, _, deployment, _, _, _ = fixture()
    timing = lexical.verify_panel(*fixture())
    deployment["small"]["hostname"] = "test-host"
    proof = {"verified": True, "engine_prefill_ms": 2.0}
    monkeypatch.setattr(metrics, "configure_profile", lambda *_: None)
    monkeypatch.setattr(metrics, "metrics", lambda x: x)
    monkeypatch.setattr(metrics, "metric_evidence", lambda *_: proof)
    members = {}
    rows = []
    for j in native["items"]:
        uid, b = j["uid"], j["boundary"]
        key = digest(uid)
        n = len(b["input_ids"])
        raw = dict(
            item_id=uid,
            status="ok",
            input_ids_sha256=b["input_ids_sha256"],
            context_tokens=n,
            usage={"prompt_tokens": n, "completion_tokens": 1},
            first_token_ids=[7],
            metrics=proof,
            ttft_ms=200.0,
        )
        members[key + ".json"] = json.dumps(raw).encode()
        for phase in ["before", "after"]:
            members[key + "." + phase + ".metrics.gz"] = gzip.compress(b"metrics")
        rows.append(
            dict(
                uid=uid,
                original_sha256=b["input_ids_sha256"],
                tokens=n,
                ttft_ms=200.0,
                server_prefill_ms=2.0,
                server_prefill_verified=True,
                first_token=7,
            )
        )
    members["summary.json"] = json.dumps(dict(n=64, plan_sha256="plan", rows=rows, total_ttft_ms=12800.0)).encode()
    members["deployment.json"] = json.dumps(
        dict(
            revision=lexical.SMALL_REVISION,
            image=lexical.IMAGE,
            hostname="test-host",
            command=["--no-enable-prefix-caching", "--tensor-parallel-size", "8", "--max-num-seqs", "1"],
            download_metadata={"model": lexical.SMALL_REVISION},
        )
    ).encode()
    archive = tmp_path / "standalone-panel.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            stream.addfile(info, io.BytesIO(data))
    receipt = tmp_path / "verified.json"
    receipt.write_text(
        json.dumps(
            dict(
                readback_verified=True,
                sha256=lexical.sha(archive),
                summary_sha256=hashlib.sha256(members["summary.json"]).hexdigest(),
            )
        )
    )
    result = lexical.verify_standalone(tmp_path, lexical.sha(receipt), native, timing, deployment)
    assert result["n"] == 64 and result["overall_ratio_of_total_elapsed"] > 1
    native["items"][0]["boundary"]["input_ids_sha256"] = "changed"
    with pytest.raises(ValueError, match="native compute"):
        lexical.verify_standalone(tmp_path, lexical.sha(receipt), native, timing, deployment)


def test_packed_scope_keeps_actual_four_rank_donor_proofs():
    args = fixture()
    scope = "lexical-concentration-dev64-packed-concurrent-cold-v1"
    args[2]["scope"] = args[3]["scope"] = scope
    for row in args[4]:
        row["scope"] = scope
    assert lexical.verify_panel(*args)["genuine_transfer_case_fraction"] == 22 / 64
    args[4][1]["capture"]["actual_qkv_proofs"].pop()
    with pytest.raises(ValueError, match="donor rank"):
        lexical.verify_panel(*args)
