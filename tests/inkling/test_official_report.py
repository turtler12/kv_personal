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


def test_control_label_is_applied_before_raster_and_svg_export(tmp_path, monkeypatch):
    import matplotlib.figure

    from scripts.inkling_official_report import draw, metrics

    observed = []
    original = matplotlib.figure.Figure.savefig

    def record(figure, *args, **kwargs):
        observed.append([text.get_text() for text in figure.axes[0].get_legend().get_texts()])
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", record)
    png = tmp_path / "control.png"
    svg = draw(metrics([]), "Same Small tokens, no learned correction", png, mapped_label="Compressed Small")
    assert len(observed) == 2
    assert all(labels == ["Native Mini", "Compressed Small", "Native Small"] for labels in observed)
    assert "Compressed Small" in svg and "Mini → Small" not in svg and png.stat().st_size > 0
