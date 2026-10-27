from __future__ import annotations

import importlib
import json


def test_user_task_file_registers_and_loads(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    root = tmp_path / "kvt-raw" / "taskdata"
    root.mkdir(parents=True)
    rec = {
        "bench": "user_demo",
        "version": "v1",
        "thinking": False,
        "max_new": 32,
        "docs": [
            {"doc_id": "g1", "context": "Alpha context", "split": "train"},
            {"doc_id": "g2", "context": "Beta context", "split": "val"},
            {"doc_id": "g3", "context": "Gamma context", "split": "test"},
        ],
        "train": [{"id": "a", "doc_id": "g1", "question": "Q?", "answer": "A"}],
        "val": [{"id": "b", "doc_id": "g2", "question": "Q?", "answer": "B"}],
        "test": [{"id": "c", "doc_id": "g3", "question": "Q?", "answer": "C"}],
    }
    path = root / "user_demo-v1.json"
    path.write_text(json.dumps(rec))

    import kvt.reason as reason
    import kvt.user_task_benches as user

    for key in list(reason.REASON_BENCHES):
        if key.startswith("user_demo"):
            reason.REASON_BENCHES.pop(key)
    importlib.reload(user)

    assert reason.REASON_BENCHES["user_demo_task_train"].load()[0].context == "Alpha context"
    assert reason.REASON_BENCHES["user_demo_task_val"].thinking is False
    eval_bench = reason.REASON_BENCHES["user_demo_eval"]
    item = eval_bench.load()[0]
    assert eval_bench.check(eval_bench.extract("<think>x</think> C\n"), item)


def test_prebuilt_user_task_is_valid_task_corpus(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    root = tmp_path / "kvt-raw" / "taskdata"
    root.mkdir(parents=True)
    path = root / "user_demo-v1.json"
    path.write_text(json.dumps({"bench": "user_demo", "docs": [], "train": [], "val": []}))

    from kvt.task_corpus import pin
    from kvt.taskdata import build

    assert build("user_demo") == path
    assert pin("user_demo").dataset_id == "kvt-task/user_demo-v1"
