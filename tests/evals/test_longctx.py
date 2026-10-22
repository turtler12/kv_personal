"""fair-evals: RULER / OpenAI MRCR scorers (the reference metrics) and the stratified eval-set order."""

from __future__ import annotations

from kvt.evals.benches.core import Record
from kvt.evals.benches.longctx import mrcr_bin, mrcr_transcript, round_robin_cells
from kvt.scoring.mrcr import grade
from kvt.scoring.ruler import ruler_score


def test_ruler_metric() -> None:
    assert ruler_score("The numbers are 123 and 456.", ["123", "456", "789"], "niah_multivalue") == 2 / 3
    assert ruler_score("It is PARIS.", ["paris", "lyon"], "qa_1") == 1.0          # part: any reference
    assert ruler_score("no idea", ["paris"], "qa_2") == 0.0
    assert ruler_score("a\x00b 77", ["77"], "vt") == 1.0


def test_mrcr_grade() -> None:
    assert grade("abcHello world", "abcHello world", "abc") == 1.0
    assert grade("Hello world", "abcHello world", "abc") == 0.0                   # the prefix is required
    assert 0.0 < grade("abcHello", "abcHello world", "abc") < 1.0


def test_round_robin_and_bins() -> None:
    cells = {(k, t): [Record(id=f"{k}-{t}-{i}", fields={}) for i in range(5)] for k in (1, 2) for t in ("a", "b")}
    out = round_robin_cells(cells, "s", 3)
    assert len(out) == 12 and len({r.id.rsplit("-", 1)[0] for r in out[:4]}) == 4   # first 4 = one per cell
    assert [mrcr_bin(c) for c in (1000, 4 * 6000, 4 * 9000, 4 * 300_000, 4 * 2_000_000)] == [0, 0, 1, 6, 7]
    assert mrcr_transcript([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]) == \
        "User: hi\n\nAssistant: yo"
