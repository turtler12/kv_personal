import json
from pathlib import Path

import pytest

from scripts import inkling_long_quality_runner as r


def fixture(tmp_path):
    source = tmp_path / "frozen"
    source.mkdir()
    root = tmp_path / "run"
    root.mkdir()
    values = {
        "runtime-plan.json": dict(plan_sha256="frozen", items=[dict(uid=str(i)) for i in range(9)]),
        "routes.json": {},
        "index.json": {},
        "references.json": ["SECRET"],
    }
    for name, value in values.items():
        (source / name).write_text(json.dumps(value))
    (source / "manifest.json").write_text(json.dumps(dict(files={n: r.sha(source / n) for n in values})))
    return dict(frozen_inputs=str(source), approved_plan_sha256="frozen"), root


def test_runtime_mount_file_excludes_reference_sidecar_and_requires_real_pin(tmp_path):
    config, root = fixture(tmp_path)
    path, bundle = r.frozen_bundle(config, root)
    assert set(bundle) == {"plan", "routes", "index"} and "SECRET" not in path.read_text()
    config["approved_plan_sha256"] = "wrong"
    with pytest.raises(ValueError, match="pinned"):
        r.frozen_bundle(config, root)


def test_any_frozen_physical_mutation_blocks_queue(tmp_path):
    config, root = fixture(tmp_path)
    (Path(config["frozen_inputs"]) / "references.json").write_text("changed")
    with pytest.raises(ValueError, match="SHA"):
        r.frozen_bundle(config, root)


def test_stock_controls_preserve_three_exact_ids_and_real_metric_snapshots(tmp_path, monkeypatch):
    from scripts import inkling_long_quality_stock as stock

    calls = []
    monkeypatch.setattr(stock.native, "fetch", lambda path: "metrics text")
    monkeypatch.setattr(stock.native, "metrics", lambda text: {})
    monkeypatch.setattr(stock.native, "native", lambda metrics: None)
    monkeypatch.setattr(stock.native, "metric_evidence", lambda a, b, n: dict(verified=True, engine_prefill_ms=12))

    def stream(job, **kwargs):
        calls.append(job["input_ids"])
        return dict(status="ok", ttft_ms=20, frames=[dict(choices=[dict(token_ids=[8])])])

    monkeypatch.setattr(stock.native, "stream_request", stream)
    jobs = [
        dict(
            uid=str(i),
            source_task=task,
            boundary=dict(
                input_ids=[1, i, 2],
                input_ids_sha256=stock.native.sha(stock.native.canonical([1, i, 2])),
                prompt_sha256="prompt",
            ),
        )
        for i, task in enumerate(["niah_single_1", "vt", "fwe"])
    ]
    stock.collect(tmp_path, jobs, "frozen", dict(actual="deployment"))
    assert calls == [[1, i, 2] for i in range(3)]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["n"] == 3 and len(list(tmp_path.glob("*.metrics.gz"))) == 6
    assert all(r["engine_prefill_verified"] for r in summary["rows"])


def test_standalone_resume_preserves_failed_attempt(tmp_path):
    root = tmp_path / "standalone" / "65536" / "mini"
    root.mkdir(parents=True)
    result = root / "outcome.json"
    result.write_text(json.dumps({"status": "error"}))
    with pytest.raises(ValueError, match="prior standalone attempt failed"):
        r.standalone({}, {"length": 65536}, tmp_path, "mini")
    assert not (root / "intent.json").exists()
    result.write_text(json.dumps({"status": "complete"}))
    r.standalone({}, {"length": 65536}, tmp_path, "mini")
