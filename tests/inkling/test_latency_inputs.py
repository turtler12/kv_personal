"""Exact-length source handling independent of downloaded tokenizer artifacts."""

import json
from types import SimpleNamespace

import pytest

from scripts.inkling_latency_inputs import build_sweeps, documents, json_array_rows, longbench_documents


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


def test_distinct_sources_and_nested_real_prefixes():
    docs = documents({"items": [{"uid": "q1", "eval_id": "quality_chat@off", "context": "ABCDE"},
                                 {"uid": "q2", "eval_id": "quality_chat@off", "context": "ABCDE"},
                                 {"uid": "synthetic", "eval_id": "ruler@off", "context": "padding"}]},
                     [{"article_id": "story", "article": "FGHIJK"}])
    assert len(docs) == 2
    rows, report, corpora = build_sweeps(docs, CharacterTokenizer(), "tok@pin", [2, 8, 20], 1, 100, 42)
    assert [len(r["input_ids"]) for r in rows] == [2, 8]
    assert rows[1]["input_ids"][:2] == rows[0]["input_ids"]
    assert rows[1]["mapped_context_tokens"] == 7
    assert rows[1]["native_suffix_tokens"] == 1
    assert len(corpora[0]["documents"]) == 2
    assert report["unsupported"][0]["reason"] == "insufficient distinct real source text"
    assert len(corpora[0]["text"]) == 12  # 11 genuine characters and one separator.


def test_model_limit_reserves_generation_space():
    docs = documents({"items": [{"uid": "q", "eval_id": "quality_chat@off", "context": "a real short text"}]}, [])
    rows, report, _ = build_sweeps(docs, CharacterTokenizer(), "tok@pin", [4, 8], 1, 8, 42)
    assert len(rows) == 1
    assert "context limit" in report["unsupported"][0]["reason"]


def test_reproducible_stream_order_and_no_synthetic_extension():
    docs = documents({"items": [{"uid": str(i), "eval_id": "longbench2_chat@off",
                                 "context": f"real document {i}"} for i in range(8)]}, [])
    first = build_sweeps(docs, CharacterTokenizer(), "tok@pin", [4, 32], 3, 100, 42)
    assert first == build_sweeps(docs, CharacterTokenizer(), "tok@pin", [4, 32], 3, 100, 42)
    for corpus in first[2]:
        assert len({d["sha256"] for d in corpus["documents"]}) == len(corpus["documents"])


def test_length_guard_rejects_no_receiver_token():
    with pytest.raises(ValueError, match=">=2"):
        build_sweeps([], CharacterTokenizer(), "tok@pin", [1], 1, 100, 42)


def test_streaming_array_respects_chunk_boundaries_and_unicode(tmp_path):
    path = tmp_path / 'source.json'
    rows = [{'_id': str(i), 'context': 'A genuine 文 document ' + str(i)} for i in range(8)]
    path.write_text(json.dumps(rows, ensure_ascii=False))
    assert list(json_array_rows(path, chunk_chars=7)) == rows
    selected = longbench_documents(path, 3, 42)
    assert len(selected) == 3
    assert all(d['text'] in {r['context'] for r in rows} for d in selected)
    path.write_text(json.dumps(list(reversed(rows))))
    assert selected == longbench_documents(path, 3, 42)


def test_streaming_array_rejects_truncated_source(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text('[{"context":"complete"}, {"context":"broken')
    with pytest.raises(ValueError, match='truncated'):
        list(json_array_rows(path, chunk_chars=3))


def test_longbench_deduplicates_and_never_extracts_answers(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text(json.dumps([{'_id': i, 'context': 'One full real source.', 'answer': 'A'} for i in range(5)]))
    selected = longbench_documents(path, 3, 42)
    assert len(selected) == 1
    assert selected[0]['text'] == 'One full real source.'
    assert 'answer' not in selected[0] and 'answer' not in selected[0]['sources'][0]


def test_largest_input_reserves_exact_one_output_token():
    doc = documents({'items': [{'uid': 'doc', 'eval_id': 'quality_chat@off', 'context': 'abcdefghijkl'}]}, [])
    rows, report, _ = build_sweeps(doc, CharacterTokenizer(), 'tok@pin', [7, 8], 1, 8, 42)
    assert [r['context_tokens'] for r in rows] == [7]
    assert rows[0]['mapped_context_tokens'] + rows[0]['native_suffix_tokens'] + 1 == 8
    assert report['unsupported'][0]['tokens'] == 8
