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


def test_compact_report_uses_verified_declared_panel_denominator(tmp_path):
    import json

    from scripts.inkling_official_compact_report import build
    from scripts.inkling_official_inventory import sha

    paired = tmp_path / "paired.jsonl"
    paired.write_text("")
    summary = dict(paired_sha256=sha(paired), requested_tasks=["quality_chat@off"], requested_questions=100)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    output = tmp_path / "quality100"
    result = build(paired, output)
    assert result["requested_questions"] == 100
    page = output.with_suffix(".html").read_text()
    assert "0 / 100 requested" in page and "full benchmark suite: 1,300" in page
    summary["requested_questions"] = 99
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="denominator differs"):
        build(paired, output)
    summary["paired_sha256"] = "wrong"
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="does not match"):
        build(paired, output)


def test_declared_compact_panel_does_not_mark_unrequested_tasks_pending():
    from scripts.inkling_official_report import draw, metrics

    svg = draw(metrics([]), "QuALITY confirmation", tasks=["quality_chat@off"])
    assert "QuALITY" in svg and "LongBench" not in svg and "MATH-500" not in svg
    with pytest.raises(ValueError, match="benchmark subset"):
        draw(metrics([]), "Invalid", tasks=["unknown"])
