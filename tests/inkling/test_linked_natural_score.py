import json

import pytest

from scripts import inkling_linked_natural_score as s


def fixture(tmp_path, monkeypatch):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return path

    jobs = [dict(uid=str(i), declared_window=w) for i, w in enumerate([65536, 65536, 131072, 131072, 262144, 262144])]
    plan = dict(items=jobs, description="café")
    plan["plan_sha256"] = s.plan_digest(plan)
    routes = dict(routes={j["uid"]: dict(route="native") for j in jobs}, route_freeze_sha256="routes")
    bundle = dict(natural=dict(plan=plan, routes=routes), freeze={}, windows=[131072, 262144])
    manifest = dict(files={})
    path = write("offline-scoring/input-manifest.json", manifest)
    declaration = dict(input_manifest_sha256=s.sha(path))
    write("runtime-only.json", bundle)
    write("predeclaration.json", declaration)
    write("offline-scoring/runtime-plan.json", plan)
    write("offline-scoring/routes.json", routes)
    write("offline-scoring/references.json", [])
    write("131072/qualification.json", dict(qualified=False))
    monkeypatch.setattr(s, "PLAN", plan["plan_sha256"])
    monkeypatch.setattr(s, "ROUTES", "routes")
    monkeypatch.setattr(s, "RUNTIME", s.plan_digest(bundle))
    monkeypatch.setattr(s, "DECLARATION", s.plan_digest(declaration))
    return write


def test_unqualified_natural_window_stays_unevaluated(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    rows, summary = s.score_window(tmp_path, 131072)
    assert not rows and summary["n"] == 0 and summary["not_evaluated"]
    assert summary["service_transfer_n"] == 0 and not summary["confirmation_release_authority"]
    assert "mean_score" not in summary


def test_no_hidden_model_attempts_in_unqualified_window(tmp_path, monkeypatch):
    write = fixture(tmp_path, monkeypatch)
    write("profiles/131072/measurements/attempt.json", {})
    with pytest.raises(ValueError, match="model attempts"):
        s.score_window(tmp_path, 131072)


def test_frozen_gold_manifest_must_match_before_scoring(tmp_path, monkeypatch):
    write = fixture(tmp_path, monkeypatch)
    write("offline-scoring/input-manifest.json", dict(files={}, tampered=True))
    with pytest.raises(ValueError, match="manifest changed"):
        s.score_window(tmp_path, 131072)
