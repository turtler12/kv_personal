from __future__ import annotations

import pytest

from router.research.real_kv_transfer.rollout_corpus import (
    build_corpus_payload,
    token_hash,
)


class _Tokenizer:
    def decode(self, tokens, *, skip_special_tokens=True):
        assert skip_special_tokens
        return " ".join(str(token) for token in tokens)


def _progress(tokens: list[int]) -> dict:
    sample_id = {"token_offset": 0, "token_sha256": token_hash(tokens)}
    row = {
        "candidate_token_ids": [9, 10],
        "oracle_token_ids": [9, 10],
        "common_prefix_tokens": 2,
    }
    return {
        "wikitext": {
            "expected_samples": 1,
            "completed_sample_ids": [sample_id],
            "rollout": {"oracle": [row], "mapped": [row], "direct": [row]},
        }
    }


def test_build_corpus_payload_reconstructs_and_decodes_tokens() -> None:
    tokens = [1, 2, 3, 4]
    payload = build_corpus_payload(
        progress=_progress(tokens),
        all_token_ids=tokens,
        tokenizer=_Tokenizer(),
        source_run="run",
        source_progress_sha256="a" * 64,
        prefix_tokens=2,
        continuation_tokens=2,
        judge_model_id="judge",
        judge_model_revision="b" * 40,
    )

    assert payload["case_count"] == 1
    assert payload["cases"][0]["prompt_text"] == "1 2"
    assert payload["cases"][0]["outputs"]["mapped"]["text"] == "9 10"
    assert payload["rollout_tokens"] == 2


def test_build_corpus_payload_refuses_incomplete_or_mismatched_data() -> None:
    tokens = [1, 2, 3, 4]
    progress = _progress(tokens)
    progress["wikitext"]["expected_samples"] = 2
    with pytest.raises(ValueError, match="complete"):
        build_corpus_payload(
            progress=progress,
            all_token_ids=tokens,
            tokenizer=_Tokenizer(),
            source_run="run",
            source_progress_sha256="a" * 64,
            prefix_tokens=2,
            continuation_tokens=2,
            judge_model_id="judge",
            judge_model_revision="b" * 40,
        )

    progress = _progress(tokens)
    progress["wikitext"]["completed_sample_ids"][0]["token_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reconstruction"):
        build_corpus_payload(
            progress=progress,
            all_token_ids=tokens,
            tokenizer=_Tokenizer(),
            source_run="run",
            source_progress_sha256="a" * 64,
            prefix_tokens=2,
            continuation_tokens=2,
            judge_model_id="judge",
            judge_model_revision="b" * 40,
        )
