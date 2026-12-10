import pytest

from scripts.inkling_official_report import metrics


def row(uid, doc, score):
    return dict(
        dataset="locomo@off", uid=uid, doc=doc, answers={arm: dict(score=score) for arm in ("small", "big", "mapped")}
    )


def test_document_bootstrap_keeps_paired_differences_and_missing_tasks():
    result = metrics([row("a", "doc1", 1.0), row("b", "doc1", 0.0), row("c", "doc2", 1.0)], draws=100)
    assert len(result) == 13
    assert result["locomo@off"]["n"] == 3
    assert result["locomo@off"]["documents"] == 2
    assert result["locomo@off"]["delta"] == dict(mean=0.0, ci95=[0.0, 0.0])
    assert result["math500@off"]["n"] == 0
    assert result["math500@off"]["arms"] == {}


def test_invalid_score_is_not_silently_plotted():
    with pytest.raises(ValueError, match="invalid official score"):
        metrics([row("bad", "d", float("nan"))])


def test_partial_report_still_identifies_every_model_arm():
    from scripts.inkling_official_report import LABELS, draw, metrics

    figure = draw(metrics([]), "Waiting for first complete chunk")
    assert all(label in figure for label in LABELS.values())
