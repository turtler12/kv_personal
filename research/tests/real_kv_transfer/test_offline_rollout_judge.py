from __future__ import annotations

import gzip
import json
from types import SimpleNamespace

import pytest

from router.research.real_kv_transfer.offline_rollout_judge import (
    CORPUS_SCHEMA,
    aggregate,
    blinded_assignment,
    build_prompt,
    load_corpus,
    parse_judgment,
    resolve_device,
)


def _case(index: int = 0) -> dict:
    return {
        "index": index,
        "sample_id": {"token_offset": index * 2048, "token_sha256": "a" * 64},
        "prompt_text": "context",
        "outputs": {
            "oracle": {"text": "continuation one"},
            "mapped": {"text": "continuation two"},
            "direct": {"text": "continuation three"},
        },
    }


def test_load_corpus_accepts_gzip_and_validates_count(tmp_path):
    path = tmp_path / "corpus.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(
            {"schema_version": CORPUS_SCHEMA, "case_count": 1, "cases": [_case()]},
            handle,
        )
    assert load_corpus(path)["case_count"] == 1

    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(
            {"schema_version": CORPUS_SCHEMA, "case_count": 2, "cases": [_case()]},
            handle,
        )
    with pytest.raises(ValueError, match="case_count"):
        load_corpus(path)


def test_blinding_alternates_and_prompt_hides_variant_names():
    assert blinded_assignment(0, "mapped") == ("mapped", "oracle")
    assert blinded_assignment(1, "mapped") == ("oracle", "mapped")
    prompt, mapping = build_prompt(_case(), "mapped")
    assert mapping == {"A": "mapped", "B": "oracle"}
    assert "mapped" not in prompt.lower()
    assert "oracle" not in prompt.lower()


def test_parse_judgment_uses_last_json_and_validates_scores():
    parsed = parse_judgment(
        'preface {"x":1} {"winner":"b","a_quality":2,"b_quality":5,"reason":"better"}'
    )
    assert parsed == {"winner": "B", "a_quality": 2, "b_quality": 5, "reason": "better"}
    with pytest.raises(ValueError, match="outside"):
        parse_judgment('{"winner":"A","a_quality":0,"b_quality":5}')


def test_aggregate_unblinds_winners_and_scores():
    records = [
        {
            "candidate": "mapped",
            "label_mapping": {"A": "mapped", "B": "oracle"},
            "judgment": {"winner": "A", "a_quality": 4, "b_quality": 3},
        },
        {
            "candidate": "mapped",
            "label_mapping": {"A": "oracle", "B": "mapped"},
            "judgment": {"winner": "tie", "a_quality": 4, "b_quality": 4},
        },
        {
            "candidate": "direct",
            "label_mapping": {"A": "direct", "B": "oracle"},
            "judgment": None,
        },
    ]
    summary = aggregate(records)
    assert summary["mapped"]["wins"] == {"mapped": 1, "oracle": 0, "tie": 1}
    assert summary["mapped"]["candidate_mean_quality"] == 4.0
    assert summary["direct"]["parse_failures"] == 1


def test_resolve_device_prefers_cuda_then_mps() -> None:
    torch = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    assert resolve_device("auto", torch) == ("cuda", "bf16")
    assert resolve_device("mps", torch) == ("mps", "fp16")

    unavailable = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        cuda=SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("auto", unavailable)
