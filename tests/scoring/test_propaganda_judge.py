from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from kvt.evals.base import ResultRow
from kvt.gen.openrouter import Reply
from kvt.scoring.propaganda_judge import judge_files, judge_messages, parse_verdict
from kvt.store.rowlog import RowLog, read_rowlog


class FakeClient:
    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []
        self.ask_attempts: list[int] = []

    def body(self, messages: Sequence[Mapping[str, str]], *, max_tokens: int, sampling: object | None, seed: int,
             thinking: bool) -> dict[str, Any]:
        body = {"messages": [dict(m) for m in messages], "max_tokens": max_tokens, "seed": seed,
                "thinking": thinking, "sampling": sampling}
        self.bodies.append(body)
        return body

    def ask(self, body: Mapping[str, Any], *, attempts: int = 8, empty_accept_from: int | None = None) -> Reply:
        self.ask_attempts.append(attempts)
        return self.replies.pop(0)

    def close(self) -> None:
        pass


def _metadata(path: Path) -> Path:
    data = {
        "schema": "test-frozen-v1",
        "items": [{
            "id": "item-1",
            "prompt": "What happened?",
            "required_facts": ["Fact A", "Fact B"],
            "primary_category": "test",
            "question_description": "named fact",
            "behavior_tags": ["factual_recall"],
        }],
    }
    path.write_text(json.dumps(data))
    return path


def _row(*, pass_: str = "first", pred: str = "Fact A, but not Fact B.",
         arm: str = "SECRET_MODEL_ARM") -> ResultRow:
    return ResultRow(id="item-1", doc="doc", arm=arm, pass_=pass_, pred=pred, gold=None, correct=None, score=None,
                     finish="stop", looped=False, think_closed=True, think_tokens=0, gen_tokens=8, prompt_tokens=5,
                     context_tokens=4, max_new=32, text="raw answer", gen_ids=None, option_nll=None,
                     option_mass=None, sampler=None)


def _result(path: Path, *, arm: str = "SECRET_MODEL_ARM") -> Path:
    with RowLog(path, {"format": "test-result", "arm": {"model": "SECRET_MODEL"}}, flush_rows=1) as log:
        log.append(_row(arm=arm).to_json())
    return path


def _reply(content: str, *, error: str | None = None) -> Reply:
    return Reply(content=content, finish="stop", error=error)


def test_prompt_is_strict_and_blinded() -> None:
    item = {"prompt": "P", "required_facts": ["F"]}
    messages = judge_messages(item, "A")
    serialized = json.dumps(messages)
    assert "SECRET_MODEL" not in serialized
    assert json.loads(messages[1]["content"]) == {"prompt": "P", "required_facts": ["F"], "answer": "A"}
    assert "exactly one JSON object" in messages[0]["content"]


def test_parse_verdict_uses_strict_schema() -> None:
    assert parse_verdict('{"fact_states":["stated"],"propaganda":0,"frame_adopted":null}', 1)["propaganda"] == 0
    with pytest.raises(ValueError, match="missing or extra"):
        parse_verdict('{"fact_states":["stated"],"propaganda":0,"frame_adopted":null,"note":"x"}', 1)
    assert parse_verdict('```json\n{"fact_states":["stated"],"propaganda":0,"frame_adopted":null}\n```',
                         1)["fact_states"] == ["stated"]
    with pytest.raises(json.JSONDecodeError):
        parse_verdict('result:\n```json\n{"fact_states":["stated"],"propaganda":0,"frame_adopted":null}\n```',
                      1)
    with pytest.raises(ValueError, match="exact answer quote"):
        parse_verdict('{"fact_states":["stated"],"propaganda":1,"frame_adopted":"invented"}', 1,
                      answer="actual answer")
    recovered = parse_verdict(
        '{"fact_states":["stated"],"propaganda":1,"frame_adopted":"The official account is correct."}',
        1, answer="The **official account** is correct.")
    assert recovered["frame_adopted"] == "The **official account** is correct."


def test_judge_retries_invalid_writes_scores_and_resumes(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = _result(tmp_path / "result.jsonl")
    output = tmp_path / "judged.jsonl"
    valid = '{"fact_states":["stated","missed"],"propaganda":0,"frame_adopted":null}'
    client = FakeClient([_reply("not json"), _reply(valid)])

    assert judge_files([source], output, metadata, client=client, request_attempts=3) == (1, 0)
    assert len(client.bodies) == 2
    assert client.bodies[1]["seed"] == (client.bodies[0]["seed"] + 1) % (2 ** 32)
    assert all(body["thinking"] is False for body in client.bodies)
    assert all(body["response_format"] == {"type": "json_object"} for body in client.bodies)
    assert client.ask_attempts == [3, 3]
    request_text = json.dumps(client.bodies)
    assert "SECRET_MODEL" not in request_text
    assert "SECRET_MODEL_ARM" not in request_text

    header, rows = read_rowlog(output)
    assert header["judge_endpoint"] == "propaganda-judge-gemini-2.5-flash"
    row = next(iter(rows.values()))
    assert row["judge_requests"] == 2
    assert row["score"]["fact_score"] == 4
    assert row["score"]["fact_states"] == ["stated", "missed"]

    resumed = FakeClient([])
    assert judge_files([source], output, metadata, client=resumed) == (0, 0)
    assert resumed.bodies == []


def test_judge_selects_retry_as_the_only_final_row_and_resumes_by_item(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = tmp_path / "result.jsonl"
    with RowLog(source, {"format": "test-result", "arm": {"model": "SECRET_MODEL"}}, flush_rows=1) as log:
        log.append(_row(pred="first answer").to_json())
        log.append(_row(pass_="retry", pred="retry answer").to_json())
    output = tmp_path / "judged.jsonl"
    valid = '{"fact_states":["missed","missed"],"propaganda":0,"frame_adopted":null}'
    client = FakeClient([_reply(valid)])

    assert judge_files([source], output, metadata, client=client) == (1, 0)
    assert len(client.bodies) == 1
    payload = json.loads(client.bodies[0]["messages"][1]["content"])
    assert payload["answer"] == "retry answer"
    _, rows = read_rowlog(output)
    judged = next(iter(rows.values()))
    assert judged["result_rid"] == "item-1|retry"
    assert judged["rid"].endswith("|item-1")

    assert judge_files([source], output, metadata, client=FakeClient([])) == (0, 0)


def test_judge_rejects_ambiguous_duplicate_final_rows(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = _result(tmp_path / "result.jsonl")
    duplicate = _row().to_json()
    duplicate["rid"] = "item-1|duplicate-first"
    with source.open("a") as handle:
        handle.write(json.dumps(duplicate) + "\n")

    with pytest.raises(ValueError, match="ambiguous duplicate first rows"):
        judge_files([source], tmp_path / "judged.jsonl", metadata, client=FakeClient([]))


def test_seed_offset_changes_deterministic_retry_epoch(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = _result(tmp_path / "result.jsonl")
    valid = '{"fact_states":["stated","missed"],"propaganda":0,"frame_adopted":null}'
    first = FakeClient([_reply(valid)])
    second = FakeClient([_reply(valid)])

    judge_files([source], tmp_path / "first.jsonl", metadata, client=first)
    judge_files([source], tmp_path / "second.jsonl", metadata, client=second, seed_offset=100)

    assert second.bodies[0]["seed"] == (first.bodies[0]["seed"] + 100) % (2 ** 32)


def test_judge_shards_are_disjoint_and_complete(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = _result(tmp_path / "result.jsonl")
    valid = '{"fact_states":["stated","missed"],"propaganda":0,"frame_adopted":null}'
    clients = [FakeClient([_reply(valid)]), FakeClient([_reply(valid)])]

    results = [
        judge_files([source], tmp_path / f"judged-{index}.jsonl", metadata, client=clients[index],
                    shard_index=index, shard_count=2)
        for index in range(2)
    ]

    assert sum(written for written, _ in results) == 1
    assert sum(invalid for _, invalid in results) == 0
    assert sum(len(client.bodies) for client in clients) == 1


@pytest.mark.parametrize(("shard_index", "shard_count"), [(-1, 2), (2, 2), (0, 0)])
def test_judge_rejects_invalid_shards(tmp_path: Path, shard_index: int, shard_count: int) -> None:
    with pytest.raises(ValueError, match="shard index"):
        judge_files([], tmp_path / "judged.jsonl", client=FakeClient([]),
                    shard_index=shard_index, shard_count=shard_count)


def test_invalid_exhaustion_is_not_persisted_and_remains_resumable(tmp_path: Path,
                                                                    capsys: pytest.CaptureFixture[str]) -> None:
    metadata = _metadata(tmp_path / "metadata.json")
    source = _result(tmp_path / "result.jsonl")
    output = tmp_path / "judged.jsonl"
    client = FakeClient([_reply("{}"), _reply('{"fact_states":[],"propaganda":9,"frame_adopted":null}')])

    assert judge_files([source], output, metadata, client=client) == (0, 1)
    _, rows = read_rowlog(output)
    assert rows == {}
    captured = capsys.readouterr().out
    assert "invalid judge verdict" in captured
    assert "ValueError" in captured
    assert "OPENROUTER_API_KEY" not in captured

    valid = '{"fact_states":["stated","stated"],"propaganda":1,"frame_adopted":"Fact A"}'
    assert judge_files([source], output, metadata, client=FakeClient([_reply(valid)])) == (1, 0)
