"""1015: tools/qmsum_score.py --bench qmsum_task_val keys its own key-fact file and reads queries of task items."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import qmsum_score as Q  # noqa: E402
from kvt.reason import ReasonItem  # noqa: E402


def test_bench_switch_and_query(monkeypatch, tmp_path):
    monkeypatch.setattr(Q, "reason_root", lambda: tmp_path)
    Q.set_bench("qmsum_task_val")
    try:
        assert Q.keyfacts_path() == tmp_path / "qmsum_task_val" / Q.KEYFACTS_NAME
    finally:
        Q.set_bench("qmsum")
    assert Q.keyfacts_path() == tmp_path / "qmsum" / Q.KEYFACTS_NAME
    it = ReasonItem(id="m#g0", context="c", question=Q.__dict__.get("_q", "Answer ... words.\nQuery: What was decided?"),
                    answer="ref", meta={"doc_id": "qmsum-m"})
    assert Q.query_of(it).strip() == "What was decided?"
    it2 = ReasonItem(id="m#g0", context="c", question="x", answer="ref", meta={"query": "Q2"})
    assert Q.query_of(it2) == "Q2"


def test_span_context_keeps_annotated_turns_in_order():
    from kvt.gen_qmsum import span_context

    rec = {"meeting_transcripts": [{"speaker": f"S{i}", "content": f"c{i}"} for i in range(10)]}
    assert span_context(rec, [["5", "6"], ["1", "2"], ["6", "7"]]) == "S1: c1\nS2: c2\nS5: c5\nS6: c6\nS7: c7"
    assert span_context(rec, [[8, 20]]) == "S8: c8\nS9: c9"
