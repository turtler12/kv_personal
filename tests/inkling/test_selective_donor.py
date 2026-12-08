import copy
from types import SimpleNamespace

import pytest
import torch

from kvt_vllm import inkling_selective_donor as s
from kvt_vllm.inkling_pilot import _job, freeze_plan
from kvt_vllm.inkling_transfer import digest


class Tokenizer:
    def decode(self, ids, **kwargs):
        return " ".join("needle" if i % 101 == 0 else "word" + str(i % 19) for i in ids)

    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=[77777])


def original(length=8192, question=20, uid="case"):
    ids = list(range(12 + length + question))
    b = dict(
        uid=uid,
        eval_id=uid,
        input_ids=ids,
        input_ids_sha256=digest(ids),
        native_head_tokens=12,
        mapped_context_tokens=length,
        native_suffix_tokens=question,
        prompt_tokens=len(ids),
        prompt_sha256="original",
    )
    return _job(uid, b, dict(temperature=0, seed=42, max_tokens=2048), item_id=uid, messages=[])


def positions(spans):
    return {i for a, b in spans for i in range(a, b)}


@pytest.mark.parametrize("length", [1024, 4962, 8192, 30000, 131072])
def test_bounded_donor_exact_order_disjoint_evidence_complete_dropped_ledger(length):
    j = original(length)
    out = s.selective_job(j, Tokenizer())
    p = out["selective"]
    m = out["memory"]
    donor = p["donor_input_ids"]
    ids = j["boundary"]["input_ids"]
    h, end = p["original_context"]
    assert len(donor) <= 2048
    assert donor[:h] == ids[:h] and donor[-20:] == ids[-20:]
    selected = positions(p["donor_original_spans"])
    evidence = positions(p["small_native_evidence_spans"])
    dropped = positions(p["donor_dropped_original_spans"])
    both = positions(p["dropped_by_both_models"])
    context = set(range(h, end))
    assert selected.isdisjoint(evidence) and selected.isdisjoint(dropped)
    assert selected | dropped == context and selected | evidence | both == context
    assert both.isdisjoint(selected | evidence)
    assert donor[h:-20] == [ids[i] for i in sorted(selected)]
    assert len(m["bins"]) == 32 and m["bins"][-1][1] == len(donor) - 20
    for row in p["source_position_ledger"]:
        a, b = row["original"]
        c, d = row["donor"]
        assert donor[c:d] == ids[a:b]
    assert out["replay"]["compressed_input_ids"][h:] == out["boundary"]["input_ids"][out["prefix_length"] :]
    assert out["generation"] == j["generation"]
    assert p["no_full_donor_or_attention_artifacts"] and not p["source_future_lookahead"]
    assert "salience_sha256" not in m
    assert out["memory"]["source_artifact"].startswith("selective-")


def test_planning_is_deterministic_and_does_not_read_gold_or_messages():
    j = original()
    other = copy.deepcopy(j)
    other["messages"] = [dict(gold="DO NOT READ")]
    other["answer"] = "different answer"
    first = s.selective_job(j, Tokenizer())
    second = s.selective_job(other, Tokenizer())
    assert first["selective"] == second["selective"] and first["memory"] == second["memory"]


@pytest.mark.parametrize("fault", ["donor", "overlap", "drop", "question_bin", "control"])
def test_source_ledger_fails_closed(fault):
    j = s.selective_job(original(), Tokenizer())
    if fault == "donor":
        j["selective"]["donor_input_ids"][20] += 1
    elif fault == "overlap":
        j["selective"]["donor_original_spans"].append(j["selective"]["small_native_evidence_spans"][0])
    elif fault == "drop":
        j["selective"]["donor_dropped_original_spans"].pop()
    elif fault == "question_bin":
        j["memory"]["bins"][-1][1] += 1
    else:
        j["replay"]["compressed_input_ids"][-1] += 1
    with pytest.raises(ValueError):
        s.validate_job(j)


def test_head_question_cannot_silently_exceed_source_budget():
    with pytest.raises(ValueError, match="insufficient"):
        s.selective_job(original(question=2040), Tokenizer())


def test_only_declared_four_long_get_new_requests_short_remain_historical():
    jobs = [original(2000 if i < 4 else 80, uid=str(i)) for i in range(8)]
    plan = freeze_plan(dict(kind="quality", quality={}, items=jobs))
    result = s.prepare(plan, Tokenizer())
    assert [j["uid"] for j in result["items"]] == ["0", "1", "2", "3"]
    assert [j["uid"] for j in result["historical_short_references"]] == ["4", "5", "6", "7"]
    assert result["source_plan_sha256"] == plan["plan_sha256"]


def test_pooling_never_reads_source_question_states():
    j = s.selective_job(original(), Tokenizer())
    n = len(j["selective"]["donor_input_ids"])
    end = j["selective"]["donor_question"][0]
    rows = torch.arange(n * 3).reshape(n, 3).float()
    before = s.pool(rows, j["memory"]["bins"])
    rows[end:] = float("nan")
    assert torch.equal(before, s.pool(rows, j["memory"]["bins"]))
    # Frozen linear projection commutes with averaging on each actual causal bin.
    weights = torch.arange(6).reshape(3, 2).float()
    assert torch.allclose(before @ weights, s.pool(rows @ weights, j["memory"]["bins"]))


def test_capture_submits_only_frozen_selective_ids_and_records_actual_requests(tmp_path, monkeypatch):
    jobs = [original(2000 + i if i < 4 else 80, uid=str(i)) for i in range(8)]
    plan = s.prepare(freeze_plan(dict(kind="quality", quality={}, items=jobs)), Tokenizer())
    (tmp_path / "mini").mkdir()
    calls = []

    class Engine:
        def collective_rpc(self, name, args):
            assert name == "inkling_embeddings" and len(args[0]) <= 2048
            return [dict(rank=0)]

    engine = Engine()
    monkeypatch.setattr(s.pilot, "open_engine", lambda *a: (engine, dict(identity=dict(world=1))))

    def generate(llm, ids, generation, **kwargs):
        assert llm is engine and kwargs["capture"] is True
        assert kwargs["transfer"]["inkling_artifact"] == "selective-" + digest(ids)
        calls.append(list(ids))
        return SimpleNamespace(request_id=str(len(calls)), outputs=[SimpleNamespace(token_ids=[99])])

    monkeypatch.setattr(s.pilot, "native_generate", generate)
    monkeypatch.setattr(s, "wait_capture_receipts", lambda *a: None)
    monkeypatch.setattr(s, "verify_ranks", lambda *a: [dict(rank=0)])
    s.capture(SimpleNamespace(tp=1), plan, tmp_path)
    assert calls == [j["selective"]["donor_input_ids"] for j in plan["items"]]
    assert all(len(x) <= 2048 for x in calls)
    import json

    saved = json.loads((tmp_path / "mini/capture.json").read_text())
    assert saved["complete"] and len(saved["records"]) == 4
    assert [r["request_id"] for r in saved["records"].values()] == ["1", "2", "3", "4"]
    with pytest.raises(ValueError, match="previously attempted"):
        s.capture(SimpleNamespace(tp=1), plan, tmp_path)
    assert len(calls) == 4


def test_linear_overlap_ranking_keeps_original_fractional_ties():

    cells = [{"range": [i, min(i + 256, 4020)], "score": (i // 256 % 4) / 3} for i in range(12, 4020, 256)]
    ranges = [[19, 386], [741, 1738], [1801, 4020]]
    chunks = [[p, min(b, p + 64)] for a, b in ranges for p in range(a, b, 64)]
    budget = 513

    def old_score(c):
        a, b = c
        return sum(r["score"] * max(0, min(b, r["range"][1]) - max(a, r["range"][0])) / (b - a) for r in cells)

    quota = budget // 128
    order = list(dict.fromkeys(min(len(chunks) - 1, (2 * i + 1) * len(chunks) // (2 * quota)) for i in range(quota)))
    order += [
        i for i in sorted(range(len(chunks)), key=lambda i: (-old_score(chunks[i]), chunks[i][0])) if i not in order
    ]
    expected = []
    for i in order:
        if budget == 0:
            break
        a, b = chunks[i]
        b = min(b, a + budget)
        expected.append([a, b])
        budget -= b - a
    assert s.representative_spans(ranges, cells, 513) == s.merge_ranges(expected)
