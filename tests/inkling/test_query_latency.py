import copy

import pytest

from kvt_vllm import inkling_query_latency as latency


def test_tp4_actual_rank_must_match_all_frozen_passage_order():
    p = dict(uid="u", candidates=[1, 2], shortlist_cpu_ms=1, policy={"frozen": True})
    rows = [dict(range=[10, 20], mean_query_logprob=-1), dict(range=[20, 30], mean_query_logprob=-2)]
    parent = dict(shortlists={"u": p}, rerank_receipts={"u": dict(rows=rows)})
    latency.match_inputs(dict(p, shortlist_cpu_ms=99), dict(rows=rows), parent, "u")
    bad = copy.deepcopy(rows)
    bad[1]["mean_query_logprob"] = 0
    with pytest.raises(ValueError, match="ranked passage"):
        latency.match_inputs(p, dict(rows=bad), parent, "u")
    with pytest.raises(ValueError, match="shortlist differs"):
        latency.match_inputs(dict(p, candidates=[2, 1]), dict(rows=rows), parent, "u")
