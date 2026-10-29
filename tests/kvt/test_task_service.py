from __future__ import annotations

import json

import pytest

from kvt.task_service import ApiKeyError, QuotaError, TaskService


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def sample_rows(n=4, groups=2):
    return [{"id": f"item-{i}", "group_id": f"g{i % groups}", "context": f"document body {i} " * 20,
             "query": f"question {i}?", "reference": f"answer {i}"} for i in range(n)]


def test_issue_authenticate_and_revoke(tmp_path):
    service = TaskService(tmp_path)
    secret, record = service.issue_key("Acme Corp")
    assert secret.startswith("kvt_sk_")
    assert record.customer == "acme_corp"
    assert service.authenticate(secret).key_id == record.key_id

    stored = json.loads((tmp_path / "keys.json").read_text())
    assert secret not in json.dumps(stored), "secret must never be stored"

    with pytest.raises(ApiKeyError, match="malformed"):
        service.authenticate("sk-wrong-prefix")
    with pytest.raises(ApiKeyError, match="unknown"):
        service.authenticate("kvt_sk_doesnotexist")

    service.revoke_key(record.key_id)
    with pytest.raises(ApiKeyError, match="revoked"):
        service.authenticate(secret)
    with pytest.raises(ApiKeyError, match="unknown key id"):
        service.revoke_key("key_missing")


def test_create_project_and_usage_log(tmp_path):
    service = TaskService(tmp_path / "svc")
    secret, _ = service.issue_key("beta")
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows())

    status = service.create_project(secret, project="My Support Bot", data=data)
    assert status["stage"] == "ingested"
    assert status["bench"] == "user_my_support_bot"

    rows = service.usage(secret)
    assert [r["event"] for r in rows] == ["create_project"]
    assert rows[0]["project"] == "my_support_bot"

    assert service.status(secret, "My Support Bot")["stage"] == "ingested"
    with pytest.raises(FileExistsError):
        service.create_project(secret, project="my support bot", data=data)
    with pytest.raises(FileNotFoundError):
        service.status(secret, "other")


def test_project_quota(tmp_path):
    service = TaskService(tmp_path / "svc")
    secret, _ = service.issue_key("tiny", max_projects=1)
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows())
    service.create_project(secret, project="one", data=data)
    with pytest.raises(QuotaError, match="max 1"):
        service.create_project(secret, project="two", data=data)


def test_train_quota_enforced(tmp_path):
    service = TaskService(tmp_path / "svc")
    secret, record = service.issue_key("runner", max_train_runs_per_day=1)
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows())
    service.create_project(secret, project="p", data=data)

    key = service.authenticate(secret)
    service._record_usage(key, "train", project="p", commands=0, failed=0)
    with pytest.raises(QuotaError, match="exhausted 1"):
        service.train(secret, "p", dry_run=True)


def test_customers_are_isolated(tmp_path):
    service = TaskService(tmp_path / "svc")
    key_a, _ = service.issue_key("alpha")
    key_b, _ = service.issue_key("bravo")
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows())
    service.create_project(key_a, project="secret-project", data=data)

    with pytest.raises(FileNotFoundError):
        service.status(key_b, "secret-project")
    assert service.usage(key_b) == []
    root_a = service.project_root(key_a, "secret-project")
    root_b = service.project_root(key_b, "secret-project")
    assert root_a != root_b and "alpha" in str(root_a) and "bravo" in str(root_b)


def test_prepare_records_dataset_hash(tmp_path, monkeypatch):
    service = TaskService(tmp_path / "svc")
    secret, _ = service.issue_key("gamma")
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows(n=6, groups=3))
    service.create_project(secret, project="p", data=data)

    from kvt.task_sdk import TaskAdapterProject

    def fake_prepare(self, **kwargs):
        return {"manifest": {"dataset_hash": "abc123"}, "taskdata": "x"}

    monkeypatch.setattr(TaskAdapterProject, "prepare", fake_prepare)
    result = service.prepare(secret, "p")
    assert result["manifest"]["dataset_hash"] == "abc123"
    events = [r["event"] for r in service.usage(secret)]
    assert events == ["create_project", "prepare"]
    assert service.usage(secret)[-1]["dataset_hash"] == "abc123"


def test_run_autopilot_chains_all_stages(tmp_path, monkeypatch):
    service = TaskService(tmp_path / "svc")
    secret, _ = service.issue_key("auto")
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows(n=10, groups=5))

    from kvt.task_sdk import TaskAdapterProject

    calls = []
    monkeypatch.setattr(TaskAdapterProject, "prepare",
                        lambda self, **kw: (self._write_state("prepared"),
                                            {"manifest": {"dataset_hash": "h"}, "taskdata": "t"})[1])

    class Done:
        def __init__(self, i): self.id = f"cmd{i}"; self.state = "succeeded"
        def to_dict(self): return {"id": self.id, "state": self.state}

    def fake_train(self, **kw):
        self._write_state("trained")
        return [Done(i) for i in range(5)]

    monkeypatch.setattr(TaskAdapterProject, "train", fake_train)
    stages = []
    out = service.run(secret, project="auto-bot", data=data, generic_cfg=None,
                      on_stage=stages.append)
    assert stages == ["create", "prepare", "train", "package"]
    assert out["train"] == {"commands": 5, "failed": []}
    assert (tmp_path / "svc" / "customers" / "auto" / "projects" / "auto_bot").exists()
    assert "package" in out
    events = [r["event"] for r in service.usage(secret)]
    assert events == ["create_project", "prepare", "train", "package", "run"]

    # Idempotent: a second run resumes from packaged state without re-training.
    stages2 = []
    out2 = service.run(secret, project="auto-bot", data=data, generic_cfg=None,
                       on_stage=stages2.append)
    assert "train" not in out2 and stages2 == ["package"]


def test_run_autopilot_surfaces_training_failure(tmp_path, monkeypatch):
    service = TaskService(tmp_path / "svc")
    secret, _ = service.issue_key("flaky")
    data = tmp_path / "in.jsonl"
    write_jsonl(data, sample_rows(n=10, groups=5))

    from kvt.task_sdk import TaskAdapterProject

    monkeypatch.setattr(TaskAdapterProject, "prepare",
                        lambda self, **kw: (self._write_state("prepared"),
                                            {"manifest": {"dataset_hash": "h"}, "taskdata": "t"})[1])

    class Failed:
        id, state = "fit:x", "failed"
        def to_dict(self): return {"id": self.id, "state": self.state}

    monkeypatch.setattr(TaskAdapterProject, "train",
                        lambda self, **kw: (self._write_state("training-failed"), [Failed()])[1])
    with pytest.raises(RuntimeError, match="re-run to resume"):
        service.run(secret, project="p", data=data, generic_cfg=None)
