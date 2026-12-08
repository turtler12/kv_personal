import json
from types import SimpleNamespace

import pytest

from kvt_vllm import inkling_linked_evidence as base
from kvt_vllm import inkling_linked_large_evidence as large
from kvt_vllm import inkling_linked_large_runtime as runtime
from scripts.inkling_linked_large import complete_priority


def test_budget_is_only_selector_policy_change():
    assert {k: v for k, v in large.POLICY.items() if k not in ("name", "evidence_budget")} == {
        k: v for k, v in base.POLICY.items() if k not in ("name", "evidence_budget")
    }
    assert large.POLICY["evidence_budget"] == 8192
    assert large.POLICY["donor_total_budget"] == 1024


def test_same_algorithm_at_original_budget_and_larger_geometry(monkeypatch):
    job = dict(boundary=dict(input_ids=list(range(20012)), native_head_tokens=12), prefix_length=20000)
    tok = SimpleNamespace(
        decode_batch=lambda ids, **kw: [f"background cell {x[0]}" for x in ids], decode=lambda *a, **kw: "background"
    )

    def selected(job, tokenizer, selection, policy):
        return dict(selection=selection, policy=policy)

    monkeypatch.setattr(base, "selected_job", selected)
    monkeypatch.setattr(large, "selected_job", selected)
    old = base.select(job, tok)
    expanded = large.select(job, tok)
    assert sum(b - a for a, b in expanded["selection"]["ranges"]) <= 8192
    assert len(expanded["linked_evidence"]["selected_cells"]) == 64
    monkeypatch.setattr(large, "POLICY", base.POLICY)
    assert large.select(job, tok) == old


@pytest.mark.parametrize("window,expected", [(65536, 4), (131072, 6), (262144, 6)])
def test_runtime_requests_exact_originals_without_native_answer_repeats(tmp_path, monkeypatch, window, expected):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(dict(natural={}, policy=large.POLICY)))
    monkeypatch.setattr(runtime.linked, "validate_natural", lambda *a: ([dict(uid="a"), dict(uid="b")], {}))
    captured = []
    monkeypatch.setattr(runtime.linked, "measure", lambda args, **kw: captured.append(kw))
    runtime.measure(SimpleNamespace(inputs=path, length=window))
    assert len(captured[0]["requests"]) == expected
    assert captured[0]["policy"] == large.POLICY and captured[0]["selector"] is large.select
    assert all(a in {"timing", "mapped", "evidence_only"} for _, a in captured[0]["requests"])


@pytest.mark.parametrize(
    "stage,done",
    [
        ("negative_stop", True),
        ("model_complete", True),
        ("not_triggered", True),
        ("failed", True),
        ("running", False),
        ("waiting_priorities", False),
    ],
)
def test_priority_queue_treats_rejection_as_terminal(tmp_path, stage, done):
    p = tmp_path / "status.json"
    p.write_text(json.dumps(dict(stage=stage)))
    assert complete_priority(p) is done
