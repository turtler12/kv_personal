import json
from types import SimpleNamespace

import pytest

from scripts import inkling_large_validation as v


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("lost,speed,passed", [(0, 1.5, True), (1, 3.0, False), (0, 1.49, False)])
def test_once_only_release_requires_complete_six_retention_and_actual_stock_speed(
    tmp_path, monkeypatch, lost, speed, passed
):
    source = tmp_path / "development"
    out = source / "quality-six"
    out.mkdir(parents=True)
    bundle = dict(natural=dict(plan=dict(items=[dict(uid=str(i)) for i in range(6)])))
    write(source / "runtime-only.json", bundle)
    monkeypatch.setattr(v, "DEVELOPMENT_RUNTIME", v.digest(bundle))
    rows = [
        dict(uid=str(i), answers=dict(small=dict(score=1), linked_mapped=dict(score=0 if i < lost else 1)))
        for i in range(6)
    ]
    (out / "paired.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write(out / "summary.json", dict(complete=True, n=6))
    for w in (131072, 262144):
        write(source / str(w) / "timing-comparison.json", dict(stock_over_genuine_total=speed))
    write(
        out / "source-hashes.json",
        {str(p.relative_to(source)): v.sha(p) for p in source.rglob("*.json") if not p.is_relative_to(out)},
    )
    write(out / "verified.json", dict(readback_verified=True, files={p.name: v.sha(p) for p in out.iterdir()}))
    assert v.gate(source)["passed"] is passed
    (source / "262144/timing-comparison.json").write_text("{}")
    with pytest.raises(AssertionError):
        v.gate(source)


def test_fresh_runtime_has_no_new_timing_or_native_fallback_calls(tmp_path, monkeypatch):
    from kvt_vllm import inkling_large_validation_runtime as r

    p = tmp_path / "runtime.json"
    write(p, dict(natural={}, policy=r.POLICY))
    monkeypatch.setattr(r, "validate", lambda *a: ([dict(uid="a"), dict(uid="b")], {}))
    calls = []
    monkeypatch.setattr(r.linked, "measure", lambda args, **kw: calls.append(kw))
    r.measure(SimpleNamespace(inputs=p, length=262144))
    assert calls[0]["requests"] == {(u, a) for u in ("a", "b") for a in ("mapped", "evidence_only")}
    assert calls[0]["bundle_validator"] is r.validate and calls[0]["selector"] is r.select
    assert r.PLAN == v.PLAN and r.ROUTES == v.ROUTES
