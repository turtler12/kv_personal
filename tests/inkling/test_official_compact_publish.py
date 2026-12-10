import json

import pytest

from scripts import inkling_official_compact_publish as publish


def config(tmp_path):
    return dict(source=dict(local=str(tmp_path / "run"), host="host", remote="/remote"),
                output=str(tmp_path / "answers"), membership="membership.json", native="native.jsonl",
                candidate_id="frozen", requested_tasks=["quality_chat@off"])


def test_pending_panel_never_publishes_a_quality_graph_or_tensor_scratch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(publish.subprocess, "run", lambda command, **kwargs: calls.append(command))
    seen = []

    def collect(*args):
        seen.append(args)
        return dict(actual_questions=0, requested_questions=100, complete=False)

    monkeypatch.setattr(publish, "collect", collect)
    monkeypatch.setattr(publish, "build", lambda *args: pytest.fail("no scored answers to plot"))
    result = publish.refresh(config(tmp_path))
    assert result["actual_questions"] == 0 and len(calls) == 1
    assert "--exclude=*.pt" in calls[0] and "--exclude=*.tmp" in calls[0]
    assert seen[0][-1] == ["quality_chat@off"]


def test_compact_publisher_refuses_to_lose_previously_verified_answers(tmp_path, monkeypatch):
    c = config(tmp_path)
    output = tmp_path / "answers"
    output.mkdir()
    (output / "summary.json").write_text(json.dumps(dict(actual_questions=24)))
    monkeypatch.setattr(publish.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(publish, "collect", lambda *args: dict(actual_questions=0))
    with pytest.raises(ValueError, match="lost verified answers"):
        publish.refresh(c)
