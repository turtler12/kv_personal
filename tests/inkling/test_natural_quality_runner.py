import io
import json

import pytest

from scripts import inkling_natural_quality_runner as runner
from scripts import inkling_natural_stock_answers as stock


def test_natural_gate_requires_readback_exact_window_and_no_false_release(tmp_path):
    q = dict(qualified=False, declared_window=65536, confirmation_release_authority=False)
    (tmp_path / "qualification.json").write_text(json.dumps(q))
    (tmp_path / "status.json").write_text(json.dumps(dict(stage="complete")))
    (tmp_path / "verified.json").write_text(
        json.dumps(
            dict(readback_verified=True, files={"qualification.json": runner.sha(tmp_path / "qualification.json")})
        )
    )
    assert runner.qualification(tmp_path, 65536)["qualified"] is False
    with pytest.raises(ValueError, match="foreign"):
        runner.qualification(tmp_path, 131072)
    (tmp_path / "qualification.json").write_text(json.dumps(dict(q, qualified=True)))
    with pytest.raises(ValueError, match="physical"):
        runner.qualification(tmp_path, 65536)


def test_stock_full_answer_preserves_real_ids_and_never_calls_completion_ttft(tmp_path):
    ids = [1, 2, 3]
    uid = "natural"
    job = dict(
        uid=uid,
        boundary=dict(input_ids=ids, input_ids_sha256=stock.native.sha(stock.native.canonical(ids))),
        generation=dict(max_tokens=128, seed=42, temperature=0),
    )
    frames = [
        dict(choices=[dict(token_ids=[8], finish_reason=None)]),
        dict(choices=[dict(token_ids=[9], finish_reason="stop")], usage=dict(prompt_tokens=3, completion_tokens=2)),
    ]
    payload = "".join("data: " + json.dumps(f) + "\n\n" for f in frames) + "data: [DONE]\n"

    def opener(request, timeout):
        body = json.loads(request.data)
        assert body["prompt"] == ids and body["max_tokens"] == 128 and body["return_token_ids"]
        assert not body.get("ignore_eos", False) and body["skip_special_tokens"] is False
        return io.BytesIO(payload.encode())

    stock.collect(tmp_path, [job], dict(model="actual"), opener=opener)
    record = json.loads(next((tmp_path / "answers").glob("*.raw.json")).read_text())
    assert record["status"] == "ok" and record["token_ids"] == [8, 9]
    assert record["client_ttft_ms"] is None and record["answer_streamed_first_token_ms"] is not None
    assert record["actual_input_ids"] == ids


@pytest.mark.parametrize(
    "usage,finish",
    [
        ({"prompt_tokens": 2, "completion_tokens": 1}, "stop"),
        ({"prompt_tokens": 3, "completion_tokens": 2}, "stop"),
        ({"prompt_tokens": 3, "completion_tokens": 1}, None),
    ],
)
def test_stock_full_answer_rejects_incomplete_or_foreign_usage(tmp_path, usage, finish):
    ids = [1, 2, 3]
    job = dict(
        uid="natural",
        boundary=dict(input_ids=ids, input_ids_sha256=stock.native.sha(stock.native.canonical(ids))),
        generation=dict(max_tokens=128, seed=42, temperature=0),
    )
    frame = dict(choices=[dict(token_ids=[8], finish_reason=finish)], usage=usage)
    payload = "data: " + json.dumps(frame) + "\n\ndata: [DONE]\n"
    with pytest.raises(ValueError):
        stock.collect(tmp_path, [job], dict(model="actual"), opener=lambda *a, **k: io.BytesIO(payload.encode()))
    raw = json.loads(next((tmp_path / "answers").glob("*.raw.json")).read_text())
    assert raw["status"] == "error" and raw["client_ttft_ms"] is None
