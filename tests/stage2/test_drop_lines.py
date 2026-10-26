"""Stage-2 example drops are logged one line per reason, nested per part, against the kept counts."""

from __future__ import annotations

from kvt.fit import drop_lines


def test_drop_lines_name_every_reason() -> None:
    notes = {"prompt_set": "p", "dropped_over_cap": ["a", "b"], "dropped_head_merge": [],
             "train": {"items": 4, "dropped_empty": ["c"]}, "kept_boundary_mismatch": ["d"]}
    assert drop_lines(notes, 10, 3) == [
        "2 rows dropped as over_cap (kept 10 train / 3 held-out; first a, b)",
        "train 1 rows dropped as empty (kept 10 train / 3 held-out; first c)",
        "1 rows kept with boundary_mismatch (kept 10 train / 3 held-out; first d)"]
    assert drop_lines({"dropped_over_cap": []}, 1, 1) == []
