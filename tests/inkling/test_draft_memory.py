from types import SimpleNamespace

import pytest
from test_compact_memory import Tokenizer, make_job

from kvt_vllm.inkling_compact_memory import compact_job
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_draft_memory import add_draft


class Tokens(Tokenizer):
    def encode(self, text, **_):
        return SimpleNamespace(ids=[int(i) for i in text.split()] if text == "9 8" else [700])


def test_donor_cost_and_prompt_binding():
    tok = Tokens()
    job = compact_job(make_job(97), tok, 32, 2048)
    original = job["replay"]["original_boundary"]
    attempt = dict(
        uid=job["uid"],
        arm="small",
        status="ok",
        identity=dict(model_revision="model"),
        response=dict(input_ids_sha256=original["input_ids_sha256"], text="9 8"),
        raw_generation=dict(token_ids=[1, 2, 3, 4, 9, 8], request_id="1"),
    )

    def run(mode, direct=None):
        out = add_draft(job, attempt, tok, 2, mode, direct)
        assert out["boundary"]["input_ids"][-7:] == original["input_ids"][-7:]
        return out["donor_draft"]

    assert run("prefix")["token_ids"] == [1, 2]
    final = run("final")
    assert (final["tokens_used"], final["donor_decode_steps"]) == (2, 6)
    direct = dict(
        uid=job["uid"],
        prompt_sha256=original["input_ids_sha256"],
        source_revision="model",
        limit=2,
        appended_channel_ids=[200001, 200004],
        donor_input_ids_sha256=digest(original["input_ids"] + [200001, 200004]),
        token_ids=[9],
        request_id="2",
    )
    assert run("direct", direct)["donor_decode_steps"] == 1
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        run("direct", {**direct, "donor_input_ids_sha256": "mismatch"})
