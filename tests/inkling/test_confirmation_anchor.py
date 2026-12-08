import json

import pytest

from scripts import inkling_confirmation_anchor as anchor
from scripts import inkling_confirmation_lexical as lexical
from scripts.inkling_confirmation_run import Runner


def long_fixture(window=131072):
    policy = {"name": "frozen-anchor"}
    paired = [
        dict(
            uid=task,
            source_task=task,
            original_input_ids_sha256=task,
            answers={a: dict(score=1) for a in ["native_small", "mapped", "evidence_only"]},
            timing=dict(
                client_ttft_ms=1000,
                original_input_ids_sha256=task,
                native_head_amortized=False,
                original_router=dict(route="transfer", full_original_cpu_routing_ms=10),
            ),
            stock_client_ttft_ms=1600,
            mapped_client_ttft_ms=1000,
        )
        for task in ["niah_single_1", "vt", "fwe"]
    ]
    summary = dict(
        n=3,
        declared_window=window,
        plan_sha256=anchor.LONG_PLAN,
        selector_sha256=anchor.SELECTOR,
        mapper_sha256=anchor.MAPPER,
        policy=policy,
        registration_sha256=anchor.REGISTRATION,
        cold_request_verified=True,
        native_full_credit_count=3,
        retained_native_full_credit=3,
        mapped_minus_native_pp=0,
        timing=dict(
            same_host=True,
            native_scope="compiled standalone Small TP8; exact original IDs",
            stock_total_client_ttft_ms=4800,
            mapped_total_client_ttft_ms=3000,
        ),
    )
    return summary, paired, policy


def test_long_requires_all_three_questions_quality_and_sum_ratio():
    summary, paired, policy = long_fixture()
    result = anchor.long_verdict(summary, paired, 131072, policy)
    assert result["qualified"] and result["total_stock_over_candidate_ttft"] == 1.6
    assert not result["full_panel_speed_claim"]
    paired[0]["answers"]["mapped"]["score"] = 0.99
    summary["mapped_minus_native_pp"] = -1 / 3
    summary["retained_native_full_credit"] = 2
    assert not anchor.long_verdict(summary, paired, 131072, policy)["qualified"]


@pytest.mark.parametrize("change", ["cold", "router", "ids", "stock", "tasks", "adapter"])
def test_long_rejects_missing_physical_scope(change):
    summary, paired, policy = long_fixture()
    if change == "cold":
        summary["cold_request_verified"] = False
    if change == "router":
        paired[0]["timing"]["original_router"]["full_original_cpu_routing_ms"] = 0
    if change == "ids":
        paired[0]["original_input_ids_sha256"] = "wrong"
    if change == "stock":
        summary["timing"]["native_scope"] = "eager"
    if change == "tasks":
        paired[0]["source_task"] = "other"
    if change == "adapter":
        summary["mapper_sha256"] = "old-linked"
    with pytest.raises(ValueError):
        anchor.long_verdict(summary, paired, 131072, policy)


def test_long_needs_full_credit_denominator_and_no_posthoc64k():
    summary, paired, policy = long_fixture()
    for row in paired:
        row["answers"]["native_small"]["score"] = 0.5
        row["answers"]["mapped"]["score"] = 0.5
    summary.update(native_full_credit_count=0, retained_native_full_credit=0)
    assert not anchor.long_verdict(summary, paired, 131072, policy)["qualified"]
    with pytest.raises(ValueError):
        anchor.long_verdict(summary, paired, 65536, policy)


def test_aggregate_ratio_includes_slow_first_request():
    summary, paired, policy = long_fixture()
    paired[0]["timing"]["client_ttft_ms"] = paired[0]["mapped_client_ttft_ms"] = 5000
    summary["timing"]["mapped_total_client_ttft_ms"] = 7000
    assert not anchor.long_verdict(summary, paired, 131072, policy)["qualified"]


def test_anchor_uses_correct_map_and_existing_global_exclusive_claim(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(Runner, "container", lambda self, p, a, **k: calls.append((p, a, k)))
    runner = anchor.AnchorRunner(tmp_path / "anchor", {})
    runner.container("map", ["old-module"])
    assert calls[0][1][1] == "kvt_vllm.inkling_linked_anchor_development"
    runner.container("donor", ["original"], gpu="device=0")
    assert calls[1][1] == ["original"]
    global_path = tmp_path / "global.json"
    monkeypatch.setattr(lexical, "GLOBAL_RELEASE", global_path)
    monkeypatch.setattr(lexical, "publish_file", lambda *a: None)
    monkeypatch.setattr(Runner, "claim_release", lambda *a: None)
    old = lexical.LexicalRunner(tmp_path / "old", {})
    old.claim_release({"freeze_sha256": "original-claimant"})
    before = global_path.read_bytes()
    with pytest.raises(FileExistsError):
        runner.claim_release({"freeze_sha256": "new-anchor"})
    assert global_path.read_bytes() == before
    assert runner.scoring_module == "scripts.inkling_confirmation_score"
    assert runner.publication_scope == "confirmation/repeated-anchor-service"


def test_qualification_selects_128_before_256(monkeypatch, tmp_path):
    config = dict(
        registration_file="registration",
        native_reference_directories={"small": str(tmp_path), "big": str(tmp_path)},
        native_reference_receipts={"small": "x", "big": "y"},
        development_directory="dev",
        development_plan="native",
        anchor_development_plan="anchor",
        anchor_declaration="declaration",
        donor_policy={},
        development_dry_run="dry",
    )
    dry = dict(
        valid=True,
        development_only=True,
        model_requests=0,
        sealed_payloads_read=False,
        n_transfer=22,
        n_native_fallback=42,
        selector_sha256=anchor.SELECTOR,
        mapper_sha256=anchor.MAPPER,
    )
    monkeypatch.setattr(anchor, "verify_runtime", lambda *a: None)
    monkeypatch.setattr(anchor, "sha", lambda p: anchor.REGISTRATION)
    monkeypatch.setattr(anchor, "read", lambda p: dry if p == "dry" else {})
    monkeypatch.setattr(anchor, "rows", lambda p: [])
    monkeypatch.setattr(anchor, "verified_directory", lambda *a, **k: None)
    monkeypatch.setattr(anchor, "development", lambda *a: {"qualified": True})
    seen = []

    def verdict(directory, pin, window, cfg):
        seen.append(window)
        return dict(qualified=True, window=window)

    monkeypatch.setattr(anchor, "verify_long", verdict)
    request = dict(
        registration_sha256=anchor.REGISTRATION,
        timing_window=262144,
        long_windows={str(w): dict(directory="x", receipt_sha256="p") for w in anchor.WINDOWS},
    )
    with pytest.raises(ValueError, match="first qualifying"):
        anchor.qualify(request, config)
    assert seen == [131072]
    seen.clear()
    request["timing_window"] = 131072
    assert anchor.qualify(request, config)["timing_qualification"]["window"] == 131072
    assert seen == [131072]


def test_public_receipt_import_does_not_follow_arbitrary_archive_url(monkeypatch, tmp_path):
    from types import SimpleNamespace

    receipt = dict(
        readback_verified=True,
        registration_sha256=anchor.REGISTRATION,
        window=131072,
        archive_sha256="expected",
        archive="https://untrusted.invalid",
    )
    calls = []

    def call(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=json.dumps(receipt).encode())

    monkeypatch.setattr(anchor.subprocess, "run", call)
    monkeypatch.setattr(anchor, "sha", lambda p: "expected")
    anchor.fetch_public_window(tmp_path, 131072, "r2:private/frozen")
    assert calls[1][3] == "r2:private/frozen/evidence.tar.gz"
    assert not any("https://" in x for c in calls for x in c)


def test_waiter_never_claims_global_before_long_qualification(monkeypatch, tmp_path):
    import sys

    (tmp_path / "runtime-config.json").write_text(
        json.dumps(dict(long_window_remotes={"131072": "r2:pending", "262144": "r2:pending"}))
    )
    global_path = tmp_path / "GLOBAL_RELEASE.json"
    monkeypatch.setattr(anchor, "GLOBAL_RELEASE", global_path)
    monkeypatch.setattr(anchor, "fetch_public_window", lambda *a: None)
    monkeypatch.setattr(anchor.AnchorRunner, "execute", lambda *a: pytest.fail("must not release before qualifying"))
    monkeypatch.setattr(sys, "argv", ["anchor", "--root", str(tmp_path), "--check-waiting-once"])
    anchor.main()
    assert not global_path.exists() and not (tmp_path / "release-request.json").exists()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["stage"] == "waiting_prospective_anchor_speed" and status["sealed_payloads_read"] is False


def test_consumed_global_token_prevents_even_public_fetch(monkeypatch, tmp_path):
    import sys

    (tmp_path / "runtime-config.json").write_text("{}")
    global_path = tmp_path / "GLOBAL_RELEASE.json"
    global_path.write_text("prior claimant")
    monkeypatch.setattr(anchor, "GLOBAL_RELEASE", global_path)
    monkeypatch.setattr(anchor, "fetch_public_window", lambda *a: pytest.fail("already consumed"))
    monkeypatch.setattr(sys, "argv", ["anchor", "--root", str(tmp_path), "--check-waiting-once"])
    anchor.main()
    assert global_path.read_text() == "prior claimant" and not (tmp_path / "release-intent.json").exists()
