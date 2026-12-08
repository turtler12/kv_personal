import pytest

from scripts import inkling_confirmation_lexical as lexical
from scripts import inkling_confirmation_linked as linked
from scripts.inkling_confirmation_run import Runner


def long_fixture():
    summary = dict(n=3, declared_window=131072, post_hoc_development_repair=False, mapper_sha256=linked.MAPPER)
    rows = [
        dict(
            answers=dict(small=dict(score=1), linked_mapped=dict(score=1)),
            stock_client_ttft_ms=3000,
            timing=dict(client_ttft_ms=1000, original_router=dict(route="transfer", full_original_cpu_routing_ms=20)),
        )
        for _ in range(3)
    ]
    return summary, rows


def test_long_requires_quality_and_sizable_stock_speed():
    summary, rows = long_fixture()
    verdict = linked.long_verdict(summary, rows, 131072)
    assert verdict["qualified"] and verdict["native_full_credit"] == 3
    assert not verdict["full_panel_speed_claim"]
    rows[0]["answers"]["linked_mapped"]["score"] = 0.99
    assert not linked.long_verdict(summary, rows, 131072)["qualified"]
    rows[0]["answers"]["linked_mapped"]["score"] = 1
    for r in rows:
        r["stock_client_ttft_ms"] = 1400
    assert not linked.long_verdict(summary, rows, 131072)["qualified"]


def test_reject_posthoc_or_missing_routing_cost():
    summary, rows = long_fixture()
    with pytest.raises(ValueError, match="unregistered"):
        linked.long_verdict(summary, rows, 65536)
    rows[0]["timing"]["original_router"]["full_original_cpu_routing_ms"] = 0
    with pytest.raises(ValueError, match="CPU dispatch"):
        linked.long_verdict(summary, rows, 131072)


def test_linked_map_uses_linked_policy_module(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(Runner, "container", lambda self, phase, args, **kw: calls.append((phase, args, kw)))
    runner = linked.LinkedRunner(tmp_path, {})
    runner.container("map", ["wrong-base-policy-module"])
    assert calls[0][1][1] == "kvt_vllm.inkling_linked_development"
    assert "--plan" not in calls[0][1]
    runner.container("donor", ["original"], gpu="device=0")
    assert calls[1][1] == ["original"]


def test_linked_and_lexical_share_exclusive_release_token(monkeypatch, tmp_path):
    global_path = tmp_path / "global.json"
    monkeypatch.setattr(lexical, "GLOBAL_RELEASE", global_path)
    monkeypatch.setattr(lexical, "publish_file", lambda *args: None)
    monkeypatch.setattr(Runner, "claim_release", lambda *args: None)
    a = linked.LinkedRunner(tmp_path / "linked", {})
    b = lexical.LexicalRunner(tmp_path / "lexical", {})
    a.claim_release(dict(freeze_sha256="pin"))
    with pytest.raises(FileExistsError):
        b.claim_release(dict(freeze_sha256="another"))


def test_no_full_credit_denominator_cannot_qualify():
    summary, rows = long_fixture()
    for row in rows:
        row["answers"]["small"]["score"] = 0.5
        row["answers"]["linked_mapped"]["score"] = 0.5
    assert not linked.long_verdict(summary, rows, 131072)["qualified"]


def test_native_receipt_schema_is_explicit_and_still_strict(tmp_path):
    import json

    path = tmp_path / "verified.json"
    (tmp_path / "scored.jsonl").write_text("actual")
    receipt = dict(
        r2_readback_verified=True,
        fully_scored=True,
        n=64,
        role="mini",
        files={"scored.jsonl": linked.sha(tmp_path / "scored.jsonl")},
    )
    path.write_text(json.dumps(receipt))
    pin = linked.sha(path)
    assert linked.verified_directory(tmp_path, pin, native_role="mini") == receipt
    for role in (None, "small", "unknown"):
        with pytest.raises(ValueError, match="unverified"):
            linked.verified_directory(tmp_path, pin, native_role=role)
    (tmp_path / "scored.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="published evidence changed"):
        linked.verified_directory(tmp_path, pin, native_role="mini")


def test_router_snapshot_accepts_only_formatting_of_pinned_content(tmp_path, monkeypatch):
    import json

    route = dict(routes={"original": dict(route="transfer", score=0.75)}, policy=dict(frozen=True))
    monkeypatch.setattr(linked, "ROUTER_CONTENT", linked.digest(route))
    (tmp_path / "router-freeze.json").write_text(json.dumps(route, indent=4))
    (tmp_path / "summary.json").write_text(json.dumps(dict(dispatch_sha256=linked.FROZEN)))
    linked.verify_router_snapshot(tmp_path)
    route["routes"]["original"]["route"] = "native"
    (tmp_path / "router-freeze.json").write_text(json.dumps(route, indent=4))
    with pytest.raises(ValueError, match="dispatch changed"):
        linked.verify_router_snapshot(tmp_path)
