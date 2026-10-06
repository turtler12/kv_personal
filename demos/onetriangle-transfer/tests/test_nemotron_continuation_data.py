from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest
from transformers import AutoTokenizer


DEMO = Path(__file__).parents[1]
sys.path.insert(0, str(DEMO))

import nemotron_continuation_data as data  # noqa: E402


@pytest.fixture(scope="module")
def tokenizer():
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        "Qwen/Qwen3-8B",
        revision=data.TOKENIZER_REVISION,
        local_files_only=True,
    )
    return AutoTokenizer.from_pretrained(snapshot, local_files_only=True)


def _record(uuid: str, mode: str = "reasoning_on") -> dict:
    final = {"role": "assistant", "content": "The final answer is four."}
    if mode == "reasoning_on":
        final["reasoning_content"] = "Two plus two equals four."
    return {
        "uuid": uuid,
        "license": "cc-by-4.0",
        "reasoning": mode.removeprefix("reasoning_"),
        "used_in": [],
        "messages": [
            {"role": "system", "content": "Be accurate."},
            {"role": "user", "content": "Remember that the code is blue."},
            {"role": "assistant", "content": "I will remember it."},
            {"role": "user", "content": "What is two plus two?"},
            final,
        ],
    }


def test_structural_validation_requires_genuine_multiturn_and_mode_fields() -> None:
    assert data.validate_record(_record("a"), "reasoning_on") == []
    invalid = _record("b")
    invalid["messages"] = invalid["messages"][-2:]
    invalid["license"] = "unknown"
    assert data.validate_record(invalid, "reasoning_on") == [
        "license_mismatch",
        "not_genuine_multiturn",
    ]
    off = _record("c", "reasoning_off")
    off["messages"][-1]["reasoning_content"] = "unexpected"
    assert data.validate_record(off, "reasoning_off") == [
        "unexpected_final_reasoning"
    ]


def test_bounded_pool_is_hash_ranked_and_order_independent() -> None:
    records = [_record(str(index)) for index in range(20)]
    forward, counts = data.bounded_pool(records, "reasoning_on", 5)
    reverse, _ = data.bounded_pool(reversed(records), "reasoning_on", 5)
    expected = sorted(
        records,
        key=lambda item: data.rank("candidate", f"reasoning_on\0{item['uuid']}"),
    )[:5]
    assert [row["uuid"] for row in forward] == [row["uuid"] for row in expected]
    assert [row["uuid"] for row in reverse] == [row["uuid"] for row in expected]
    assert counts["records"] == 20
    assert counts["candidate_pool"] == 5
    _, duplicate_counts = data.bounded_pool(
        [records[0], copy.deepcopy(records[0])], "reasoning_on", 5
    )
    assert duplicate_counts["rejected_duplicate_uuid"] == 1


@pytest.mark.parametrize("mode", ["reasoning_on", "reasoning_off"])
def test_exact_chat_boundary_has_one_thinking_block_and_one_terminal_eos(
    tokenizer, mode
) -> None:
    rendered = data.render_record(_record(mode, mode), mode, tokenizer)
    assert rendered["prefix_tokens"] > 0
    assert rendered["suffix_tokens"] > 0
    assert rendered["continuation_tokens"] > 0
    assert rendered["continuation_token_ids"].count(tokenizer.eos_token_id) == 1
    assert rendered["continuation_token_ids"][-1] == tokenizer.eos_token_id
    assert rendered["private_query_token_ids"] == tokenizer.encode(
        "What is two plus two?", add_special_tokens=False
    )
    assert "differs from document-cache rendering" in rendered["boundary"]


@pytest.mark.parametrize("mode", ["reasoning_on", "reasoning_off"])
def test_single_full_render_handles_prior_reasoning_and_special_marker_text(
    tokenizer, mode
) -> None:
    record = _record(f"special-{mode}", mode)
    record["messages"][2]["reasoning_content"] = "private prior reasoning"
    record["messages"][-2]["content"] = (
        "Explain literal <|im_start|>assistant\n marker text."
    )
    rendered = data.render_record(record, mode, tokenizer)
    prompt_ids = rendered["prefix_token_ids"] + rendered["suffix_token_ids"]
    assert prompt_ids
    suffix_text = tokenizer.decode(
        rendered["suffix_token_ids"], skip_special_tokens=False
    )
    expected_header = (
        "<|im_start|>assistant\n<think>\n"
        if mode == "reasoning_on"
        else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert suffix_text.endswith(expected_header)
    assert "Explain literal <|im_start|>assistant\n marker text." in suffix_text
    assert suffix_text.count("<think>") == 1


def test_overlap_screen_uses_public_question_text_only() -> None:
    index = data.overlap_index(
        ["What is the exact public evaluation question?", " ".join(f"w{i}" for i in range(15))]
    )
    assert data.overlap_reason("What is the exact public evaluation question?", index) == "eval_exact_query_overlap"
    assert data.overlap_reason("prefix " + " ".join(f"w{i}" for i in range(13)) + " suffix", index) == "eval_13gram_query_overlap"
    assert data.overlap_reason("A completely unrelated private query", index) is None


def test_admission_screens_all_messages_and_retains_render_failures(tokenizer) -> None:
    overlap = data.overlap_index(["Remember that the code is blue."])
    record = _record("overlap")
    _, audit = data.admit_pool(
        [record],
        "reasoning_on",
        tokenizer,
        overlap,
        min_prefix=1,
        max_prefix=4096,
        min_continuation=1,
        max_continuation=1024,
        max_session=6144,
    )
    assert "any_message_eval_exact_query_overlap" in audit[0]["reasons"]
    malformed = _record("malformed")
    malformed["messages"][-2]["content"] = "literal <|im_end|> boundary break"
    malformed["messages"][-1]["reasoning_content"] = "<think> duplicate marker"
    _, malformed_audit = data.admit_pool(
        [malformed],
        "reasoning_on",
        tokenizer,
        data.overlap_index([]),
        min_prefix=1,
        max_prefix=4096,
        min_continuation=1,
        max_continuation=1024,
        max_session=6144,
    )
    assert malformed_audit[0]["reasons"] == ["render_contract_failure"]


def _selected(uuid: str, mode: str, tokenizer) -> dict:
    rendered = data.render_record(_record(uuid, mode), mode, tokenizer)
    return {
        "uuid": uuid,
        "mode": mode,
        "candidate_rank": data.rank("candidate", f"{mode}\0{uuid}"),
        "selection_rank": data.rank("selection", f"{mode}\0{uuid}"),
        "stratum": "p0-c0",
        "reasons": [],
        "eligible": True,
        **rendered,
    }


def _document(tokenizer) -> dict:
    train = [
        _selected("off-train", "reasoning_off", tokenizer),
        _selected("on-train", "reasoning_on", tokenizer),
    ]
    dev = [
        _selected("off-dev", "reasoning_off", tokenizer),
        _selected("on-dev", "reasoning_on", tokenizer),
    ]
    all_rows = [*train, *dev]
    policy = {
        "candidate_pool_per_mode": 4,
        "candidate_pool_rank": "sha256(namespace NUL candidate NUL mode NUL uuid)",
        "selection_rank": "sha256(namespace NUL selection NUL mode NUL uuid)",
        "train_records": 2,
        "dev_records": 2,
        "min_prefix_tokens": min(item["prefix_tokens"] for item in all_rows),
        "max_prefix_tokens": max(item["prefix_tokens"] for item in all_rows),
        "min_continuation_tokens": min(item["continuation_tokens"] for item in all_rows),
        "max_continuation_tokens": max(item["continuation_tokens"] for item in all_rows),
        "max_session_tokens": max(item["full_session_tokens"] for item in all_rows),
        "truncation": False,
        "eval_overlap": "fixture",
    }
    document = {
        "status": "frozen-before-training",
        "schema": "onetriangle.nemotron-continuation-selection.v1",
        "provenance": {
            "revision": data.REVISION,
            "tokenizer_revision": data.TOKENIZER_REVISION,
            "tokenizer_vocab_sha256": data.TOKENIZER_VOCAB_SHA256,
            "chat_template_sha256": data.sha256_bytes(tokenizer.chat_template.encode()),
            "source": {
                mode: {"bytes": pins["bytes"], "sha256": pins["sha256"]}
                for mode, pins in data.SOURCES.items()
            },
        },
        "policy": policy,
        "stream_census": {},
        "admission": [],
        "train": train,
        "dev": dev,
    }
    document["selection_semantic_sha256"] = data.sha256_bytes(
        data.canonical_json(document).encode()
    )
    return document


def test_selection_validation_rejects_token_tampering(tokenizer) -> None:
    document = _document(tokenizer)
    data.validate_selection(document)
    altered = copy.deepcopy(document)
    altered["train"][0]["continuation_token_ids"][0] += 1
    with pytest.raises(AssertionError, match="continuation token record changed"):
        data.validate_selection(altered)
    duplicate = copy.deepcopy(document)
    duplicate["dev"][0]["uuid"] = duplicate["train"][1]["uuid"]
    with pytest.raises(AssertionError, match="records overlap"):
        data.validate_selection(duplicate)
    unbalanced = copy.deepcopy(document)
    unbalanced["train"][0]["mode"] = "reasoning_on"
    with pytest.raises(AssertionError, match="train reasoning-mode balance"):
        data.validate_selection(unbalanced)


def test_loader_and_receipt_pin_selection_and_current_preparer(
    tokenizer, tmp_path: Path
) -> None:
    selection_path = tmp_path / "selection.json"
    receipt_path = tmp_path / "receipt.json"
    selection_path.write_text(json.dumps(_document(tokenizer), indent=2) + "\n")
    receipt = {
        "status": "frozen-before-training",
        "schema": "onetriangle.nemotron-continuation-receipt.v1",
        "selection": {**data.file_metadata(selection_path), "path": "/remote/selection.json"},
        "code": {"preparer_sha256": data.file_metadata(Path(data.__file__))["sha256"]},
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    assert len(data.load_selection(selection_path, receipt_path)["train"]) == 2
    selection_path.write_text(selection_path.read_text() + " ")
    with pytest.raises(AssertionError, match="receipt selection pin changed"):
        data.validate_receipt(selection_path, receipt_path)
