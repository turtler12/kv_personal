import json

import pytest

from scripts import inkling_linked_panel_runner as runner
from scripts.inkling_confirmation_run import save


def test_runtime_projection_excludes_gold_and_keeps_exact_jobs(tmp_path, monkeypatch):
    native = dict(
        format="pilot",
        plan_sha256=runner.ORIGINAL,
        items=[dict(uid=str(i), boundary=dict(input_ids=[i])) for i in range(64)],
        quality=dict(gold="DO NOT SEND"),
    )
    jobs = [
        dict(
            uid=str(i),
            selective=dict(donor_input_ids=[i]),
            boundary=dict(input_ids=[i, 1]),
            memory=dict(native_evidence_spans=[[1, 2]]),
        )
        for i in range(32)
    ]
    linked = dict(plan_sha256=runner.LINKED_PLAN, items=jobs, selective_policy=dict(name="linked"))
    router = dict(routes={str(i): dict(route="transfer" if i < 22 else "native") for i in range(64)})
    for name, value in [("native.json", native), ("linked.json", linked), ("router.json", router), ("config.json", {})]:
        save(tmp_path / name, value)
    monkeypatch.setattr(runner, "FROZEN", runner.sha(tmp_path / "router.json"))
    monkeypatch.setattr(runner, "publish_file", lambda *args: None)
    config = dict(
        output=str(tmp_path),
        inputs=str(tmp_path / "inputs.json"),
        development_plan=str(tmp_path / "native.json"),
        linked_development_plan=str(tmp_path / "linked.json"),
        router_file=str(tmp_path / "router.json"),
        archive="unused",
    )
    runner.prepare(config)
    bundle = json.loads((tmp_path / "inputs.json").read_text())
    assert "quality" not in bundle["plan"] and "DO NOT SEND" not in (tmp_path / "inputs.json").read_text()
    assert bundle["plan"]["items"] == native["items"] and len(bundle["linked_freeze"]) == 22
    assert bundle["plan"]["source_plan_sha256"] == runner.ORIGINAL
    assert bundle["plan"]["plan_sha256"] == runner.plan_digest(
        {k: v for k, v in bundle["plan"].items() if k != "plan_sha256"}
    )


def test_shared_confirmation_has_priority_until_terminal(tmp_path):
    assert not runner.confirmation_priority_clear(tmp_path)
    save(tmp_path / "confirmation-lexical/selection-status.json", dict(stage="no_candidate_qualified"))
    save(tmp_path / "confirmation-linked/selection-status.json", dict(stage="rejected_all_preregistered_long_windows"))
    assert runner.confirmation_priority_clear(tmp_path)
    owner = tmp_path / "confirmation-linked"
    save(tmp_path / "confirmation/release-intent.json", dict(run_root=str(owner)))
    assert not runner.confirmation_priority_clear(tmp_path)
    save(owner / "status.json", dict(stage="complete"))
    assert runner.confirmation_priority_clear(tmp_path)


def test_linked_preparation_runs_inside_original_routing_clock(monkeypatch):
    from kvt_vllm import inkling_lexical_panel_timing as panel

    monkeypatch.setattr(
        panel, "lexical_evidence", lambda *args: dict(ranking=[dict(range=[12, 2012], score=1)], ranges=[[12, 1012]])
    )
    monkeypatch.setattr(panel, "route", lambda *args: dict(route="transfer", reason="concentrated"))

    def prepare(job, tok):
        return dict(linked=True)

    class Small:
        def call(self, *args):
            pass

    def measure(*args, **kwargs):
        assert kwargs["prepare_job"] is prepare
        assert kwargs["clock"]() == 1
        assert kwargs["prepare_job"](None, None) == dict(linked=True)
        return dict(status="ok", capture=dict(source_prompt_tokens=1024), terminal=dict(load_receipts=[{}] * 8))

    result = panel.run_request(
        dict(boundary=dict(native_head_tokens=12, input_ids=[1] * 2048), prefix_length=2012),
        "routed",
        None,
        Small(),
        None,
        None,
        None,
        clock=iter([1, 1.1, 1.4]).__next__,
        measure=measure,
        prepare_job=prepare,
    )
    assert result["lexical_routing_ms"] == pytest.approx(300) and result["actual_donor_tokens"] == 1024


def test_new_scope_requires_explicit_verifier_permission():
    from test_confirmation_lexical import fixture

    from scripts.inkling_confirmation_lexical import verify_panel

    native, frozen, deployment, summary, attempts, quality = fixture()
    deployment["scope"] = summary["scope"] = runner.SCOPE
    for r in attempts:
        r["scope"] = runner.SCOPE
    with pytest.raises(ValueError, match="another routed"):
        verify_panel(native, frozen, deployment, summary, attempts, quality, require_benefit=False)
    result = verify_panel(
        native, frozen, deployment, summary, attempts, quality, require_benefit=False, allowed_scopes={runner.SCOPE}
    )
    assert result["by_route"]["transfer"]["n"] == 22
