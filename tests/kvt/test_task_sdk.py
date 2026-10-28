from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from kvt.task_sdk import TaskAdapterProject
from kvt.task_train import TaskTrainingPlan, VARIANT_METHODS


def configs(_bench: str):
    return {name: {"method": name, "base": {"corpus": "task:toy"}} for name in ("ridge", "heterofold", "kvlingo")}


class FakeRunner:
    def __init__(self, fail: str | None = None):
        self.ids: list[str] = []
        self.fail = fail

    def __call__(self, command, *, cwd, env):
        assert Path(cwd).exists()
        assert isinstance(env, dict)
        self.ids.append(command.id)
        return {"returncode": 7 if command.id == self.fail else 0}


def test_variant_ladder_and_explicit_commands(tmp_path):
    assert tuple(VARIANT_METHODS) == ("B0", "B1", "B2", "B3", "B4")
    counts = []
    for variant in VARIANT_METHODS:
        plan = TaskTrainingPlan(tmp_path / variant, "toy", variant=variant, python="python", config_factory=configs, trace_counts={"train": 3, "val": 2})
        commands = plan.commands()
        counts.append(len(commands))
        assert commands[0].argv == ("python", "-m", "kvt.taskdata", "build", "toy")
        assert {command.phase for command in commands[:4]} == {"corpus", "traces"}
        for command in commands[4:]:
            assert "--run-config" in command.argv
            config = Path(command.config)
            assert config.exists()
            assert json.loads(config.read_text())["method"] in VARIANT_METHODS[variant]
            assert command.id == "fit:toy:kvlingo"
    assert counts == [5, 5, 5, 5, 5]


def test_fake_runner_resume_log_manifest_and_status(tmp_path):
    plan = TaskTrainingPlan(tmp_path, "toy", variant="B1", config_factory=configs, trace_counts={"train": 3, "val": 2})
    runner = FakeRunner()
    first = plan.run(runner)
    assert all(result.state == "succeeded" for result in first)
    assert len(runner.ids) == 5
    assert plan.status()["complete"] is True

    second_runner = FakeRunner()
    second = plan.run(second_runner, resume=True)
    assert not second_runner.ids
    assert all(result.state == "skipped" for result in second)
    records = [json.loads(line) for line in plan.log_path.read_text().splitlines()]
    assert len(records) == 5
    manifest = json.loads(plan.manifest_path.read_text())
    assert {entry["path"] for entry in manifest["files"]} == {"commands.jsonl", "configs/toy-b1-kvlingo.json"}


def test_failure_stops_and_is_resumable(tmp_path):
    plan = TaskTrainingPlan(tmp_path, "toy", variant="B1", config_factory=configs, trace_counts={"train": 3, "val": 2})
    failed = plan.run(FakeRunner("trace:toy:train"))
    assert failed[-1].state == "failed"
    resumed_runner = FakeRunner()
    resumed = plan.run(resumed_runner)
    assert [result.state for result in resumed[:2]] == ["skipped", "skipped"]
    assert resumed_runner.ids[0] == "trace:toy:train"
    assert plan.status()["complete"] is True


def test_dry_run_records_workflow_without_calling_runner(tmp_path):
    plan = TaskTrainingPlan(tmp_path, "toy", variant="B3", config_factory=configs, trace_counts={"train": 3, "val": 2})
    runner = FakeRunner()
    results = plan.run(runner, dry_run=True)
    assert not runner.ids
    assert all(result.state == "dry-run" and "python" in result.detail for result in results)
    assert plan.status()["complete"] is False


def test_new_user_project_status_does_not_require_prepared_data(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    project = TaskAdapterProject.create(tmp_path / "project", name="Fresh Project")
    status = project.status()
    assert status["stage"] == "created"
    assert status["bench"] == "user_fresh_project"
    assert set(status["training"]["states"].values()) == {"pending"}


def test_cached_reason_rows_selects_newest_complete_arm(tmp_path, monkeypatch):
    from kvt import reason

    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path))
    old = tmp_path / "bench" / "old.jsonl"
    new = tmp_path / "bench" / "nested" / "new.jsonl"
    old.parent.mkdir(parents=True)
    new.parent.mkdir(parents=True)
    old.write_text('{"id":"a","arm":"A","text":"old"}\n')
    new.write_text('{"id":"a","arm":"A","text":"new"}\n{"id":"b","arm":"A","text":"two"}\n')
    rows = TaskAdapterProject._cached_reason_rows("bench", "A", {"a", "b"})
    assert rows["a"]["text"] == "new"
    assert reason._reason_root() == tmp_path


def test_generate_from_untrained_package_fails_clearly(tmp_path):
    package = tmp_path / "package"
    package.mkdir()
    (package / "manifest.json").write_text(json.dumps({
        "spec": {"name": "x", "bench": "user_x", "variant": "B0", "prefill": "1.7B", "decode": "8B"},
        "mapper": None,
    }))
    with pytest.raises(FileNotFoundError, match="no trained mapper"):
        TaskAdapterProject.generate_from_package(package, context="c", query="q")


def test_project_jsonl_lifecycle_and_package(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(
        '{"id":"a","group_id":"g1","context":"doc","query":"q","reference":"a"}\n'
        '{"id":"b","group_id":"g2","context":"doc2","query":"q","reference":"b"}\n'
        '{"id":"c","group_id":"g3","context":"doc3","query":"q","reference":"c"}\n'
        '{"id":"d","group_id":"g4","context":"doc4","query":"q","reference":"d"}\n'
        '{"id":"e","group_id":"g5","context":"doc5","query":"q","reference":"e"}\n'
        '{"id":"f","group_id":"g6","context":"doc6","query":"q","reference":"f"}\n'
    )
    project = TaskAdapterProject.from_jsonl(tmp_path / "project", source, name="demo", bench="toy",
                                            variant="B1", config_factory=configs, trace_counts={"train": 3, "val": 2})
    assert project.status()["stage"] == "ingested"
    project.prepare(test_size=1)
    runner = FakeRunner()
    project.train(runner)
    package = project.package()
    assert (package / "task.jsonl").exists()
    assert (package / "data" / "test.jsonl").exists()
    assert (package / "project-state.json").exists()
    assert (package / "manifest.json").exists()
    package_manifest = json.loads((package / "manifest.json").read_text())
    assert package_manifest["spec"]["variant"] == "B1"
    assert any(item["path"] == "data/test.jsonl" for item in package_manifest["package_files"])
    reopened = TaskAdapterProject.open(project.root, config_factory=configs, trace_counts={"train": 3, "val": 2})
    assert reopened.spec.name == "demo"
    assert reopened.status()["stage"] == "packaged"


def test_optional_eval_hook_is_lazy(tmp_path, monkeypatch):
    eval_module = ModuleType("kvt.task_eval")
    calls = []
    eval_module.evaluate = lambda project, **kw: calls.append(("evaluate", project.spec.name, kw)) or {"score": .5}
    monkeypatch.setitem(sys.modules, "kvt.task_eval", eval_module)

    project = TaskAdapterProject.create(tmp_path, name="hooks", bench="toy", variant="B0", config_factory=configs, trace_counts={"train": 3, "val": 2})
    assert project.evaluate(split="test") == {"score": .5}
    assert calls == [("evaluate", "hooks", {"split": "test"})]


def test_jsonl_rejects_non_objects(tmp_path):
    source = tmp_path / "bad.jsonl"
    source.write_text("[]\n")
    project = TaskAdapterProject.create(tmp_path / "project", name="bad", bench="toy", config_factory=configs, trace_counts={"train": 3, "val": 2})
    with pytest.raises(ValueError, match="not an object"):
        project.ingest_jsonl(source)


def test_eval_bench_resolution(tmp_path):
    user = TaskAdapterProject.create(tmp_path / "u", name="user demo", config_factory=configs, trace_counts={"train": 3, "val": 2})
    assert user.eval_bench() == "user_user_demo_eval"
    built_in = TaskAdapterProject.create(tmp_path / "q", name="q", bench="quality", config_factory=configs, trace_counts={"train": 3, "val": 2})
    assert built_in.eval_bench() == "quality_d50q10_think"
    toy = TaskAdapterProject.create(tmp_path / "t", name="t", bench="toy", config_factory=configs, trace_counts={"train": 3, "val": 2})
    with pytest.raises(ValueError, match="no held-out eval bench"):
        toy.eval_bench()


def test_selected_rows_prefers_test_split_then_bench_items(tmp_path, monkeypatch):
    from kvt import reason
    from kvt.reason import ReasonBench, ReasonItem

    project = TaskAdapterProject.create(tmp_path, name="rows", bench="toy", config_factory=configs, trace_counts={"train": 3, "val": 2})
    items = [
        ReasonItem("i1", "ctx-a", "q1", "A", {"doc_id": "d1"}),
        ReasonItem("i2", "ctx-b", "q2", "B", {}),
    ]
    monkeypatch.setitem(reason.REASON_BENCHES, "rows_bench", ReasonBench(
        name="rows_bench", load=lambda: items, extract=str.strip, check=lambda p, i: False))
    rows = project._selected_rows("rows_bench", 2)
    assert [row["id"] for row in rows] == ["i1", "i2"]
    assert rows[0]["group_id"] == "d1"
    assert rows[1]["group_id"].startswith("doc:")
    assert rows[0]["reference"] == "A"

    data_dir = project.root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "test.jsonl").write_text(json.dumps(
        {"id": "t1", "group_id": "g1", "context": "c", "query": "q", "reference": "r"}) + "\n")
    rows = project._selected_rows("rows_bench", 2)
    assert [row["id"] for row in rows] == ["t1"]
