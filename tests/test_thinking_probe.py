from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demos" / "onetriangle-transfer"
sys.path.insert(0, str(DEMO))


def _load():
    path = DEMO / "thinking_probe.py"
    spec = importlib.util.spec_from_file_location("thinking_probe", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


probe = _load()


def _decode(text: str, finish_reason: str = "eos") -> dict:
    return {"text": text, "finish_reason": finish_reason}


def test_final_parser_requires_exactly_one_real_delimiter() -> None:
    parsed = probe.parse_final_content("reasoning 42\n</think>\n  17  \n")
    assert parsed["valid_delimiter"]
    assert parsed["reasoning_text"] == "reasoning 42\n"
    assert parsed["final_text"] == "17"
    assert not probe.parse_final_content("answer 17")["valid_delimiter"]
    assert not probe.parse_final_content("</think>17</think>")["valid_delimiter"]


def test_score_never_fishes_answer_from_reasoning_and_requires_eos() -> None:
    wrong_final = probe.score_decode(_decode("The answer is 17.</think>18"), "17")
    assert not wrong_final["parsed_final_exact_eos"]
    assert not wrong_final["raw_exact_eos"]
    truncated = probe.score_decode(
        _decode("reasoning</think>17", finish_reason="length"), "17"
    )
    assert truncated["truncated"]
    assert not truncated["parsed_final_exact_eos"]
    correct = probe.score_decode(_decode("reasoning</think>\n17\n"), "17")
    assert correct["parsed_final_exact_eos"]
    assert not correct["raw_exact_eos"]


def test_probe_selects_first_four_of_canonical_32_document_corpus() -> None:
    selected = probe.build_documents(20261004)
    canonical = probe.compositional_probe.build_probe(32, 20261004)[:4]
    assert [document["id"] for document in selected] == [
        document["id"] for document in canonical
    ]
    assert len(selected) == 4
    assert len({q["question_id"] for d in selected for q in d["questions"]}) == 8
    assert all(len(document["questions"]) == 2 for document in selected)


def test_context_and_token_hash_audits_fail_closed() -> None:
    context = "shared context"
    digest = __import__("hashlib").sha256(context.encode()).hexdigest()
    source = {"context_sha256": digest, "token_sha256": "tokens"}
    native = {"context_sha256": digest, "token_sha256": "tokens"}
    mapped = {"token_sha256": "tokens"}
    probe.require_context_hashes(source, native, mapped, context)
    mapped["token_sha256"] = "changed"
    try:
        probe.require_context_hashes(source, native, mapped, context)
    except AssertionError as error:
        assert "mapped cache token hash" in str(error)
    else:
        raise AssertionError("hash mismatch should fail")


def test_sdk_only_adds_thinking_payload_when_requested() -> None:
    client = probe.Client("http://unused")
    calls = []
    client._call = lambda action, payload: calls.append((action, payload)) or payload
    client.decode("cache", "closed", max_new_tokens=8)
    client.decode("cache", "open", max_new_tokens=1024, thinking=True)
    assert "thinking" not in calls[0][1]
    assert calls[1][1]["thinking"] is True
    assert calls[1][1]["max_new_tokens"] == 1024
