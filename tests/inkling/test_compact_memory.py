from types import SimpleNamespace

import torch

from kvt_vllm.inkling_compact_memory import compact_job, pool
from kvt_vllm.inkling_pilot import _job
from kvt_vllm.inkling_transfer import digest


class Tokenizer:
    def decode(self, ids, **_):
        return " ".join(map(str, ids))

    def encode(self, text, **_):
        return SimpleNamespace(ids=[999])


def make_job(length):
    ids = list(range(12 + length + 7))
    boundary = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        prompt_sha256="original",
        native_head_tokens=12,
        mapped_context_tokens=length,
        native_suffix_tokens=7,
    )
    return _job("doc", boundary, {"max_tokens": 8}, item_id="q", messages=[])


def test_short_memory_is_disjoint_from_native_tail():
    original = make_job(97)
    j = compact_job(original, Tokenizer(), 32, 2048)
    m = j["memory"]
    assert m["bins"][0][0] == 12 and m["bins"][-1][1] == m["native_evidence_spans"][0][0]
    assert m["native_evidence_spans"][-1][1] == original["prefix_length"]
    assert j["boundary"]["input_ids"][j["prefix_length"] :] == original["boundary"]["input_ids"][m["bins"][-1][1] :]
    assert (
        j["replay"]["compressed_input_ids"]
        == original["boundary"]["input_ids"][:12] + j["boundary"]["input_ids"][j["prefix_length"] :]
    )


def test_long_memory_covers_whole_document_with_limited_replay():
    job = make_job(4097)
    j = compact_job(job, Tokenizer(), 32, 2048)
    m = j["memory"]
    assert len(m["bins"]) == 32 and [pos for a, b in m["bins"] for pos in range(a, b)] == list(
        range(12, job["prefix_length"])
    )
    assert m["native_evidence_tokens"] <= 4097 // 4
    assert j["boundary"]["input_ids"][-7:] == job["boundary"]["input_ids"][-7:]


def test_linear_projection_commutes_with_mean_pooling():
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    w = torch.tensor([[3.0, 0.0], [2.0, 2.0], [1.0, 2.0]])
    bins = [[1, 4], [4, 10]]
    torch.testing.assert_close(pool(x, bins) @ w, pool(x @ w, bins))


def test_salience_replays_a_query_attended_chunk_without_lexical_matches():
    job = make_job(8192)
    b = job["boundary"]
    salience = {
        "head": 12,
        "end": job["prefix_length"],
        "chunk": 256,
        "mass": [[float(i == 16) for i in range(32)] for _ in range(4)],
        "original_ids_sha256": b["input_ids_sha256"],
        "q_positions": [job["prefix_length"]],
    }
    j = compact_job(job, Tokenizer(), 32, 2048, salience=salience)
    assert any(a <= 12 + 16 * 256 and stop >= 12 + 17 * 256 for a, stop in j["memory"]["native_evidence_spans"])
    assert j["memory"]["native_evidence_tokens"] <= 2048


def test_wide_short_policy_keeps_quantities_and_sparse_anchors_are_unique():
    class Words(Tokenizer):
        def decode(self, ids, **_):
            return " ".join({20: "8", 21: "Republicans", 26: "only"}.get(i, "the") for i in ids)

    original = make_job(97)
    compact = compact_job(original, Words(), 256, 8192, short_fraction=0.9, protect_literals=True, sparse=True)
    m = compact["memory"]
    visible = {i for a, b in m["native_evidence_spans"] for i in range(a, b)}
    anchors = [a for a, b in m["bins"]]
    assert {20, 21, 26} <= visible
    assert sorted(set(anchors)) == anchors and set(anchors).isdisjoint(visible)
    assert len(anchors) + len(visible) == 97
    assert all(b == a + 1 for a, b in m["bins"])
