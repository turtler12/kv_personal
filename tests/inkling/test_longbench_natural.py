from scripts import inkling_longbench_natural as n


def test_blind_order_documents_and_length_bands_ignore_all_answer_labels():
    rows = [
        dict(_id=str(i), context="doc" + str(i), answer="A", length=length)
        for i, length in enumerate([54000, 60000, 110000, 120000, 200000, 240000])
    ]
    rows += [dict(_id="00", context="doc0", answer="B", length=55000)]

    def measure(row):
        assert "answer" not in row
        return row["length"], row["_id"]

    one, audit = n.select_blind(rows[::-1], measure)
    for r in rows:
        r["answer"] = "DIFFERENT"
    two, second = n.select_blind(rows, measure)
    assert one == two and audit == second
    assert all(len(v) == 2 for v in one.values())
    assert len({r["context"] for v in one.values() for r, _ in v}) == 6
    assert [r["_id"] for r, _ in one[65536]] == ["0", "1"]


def test_band_reserves_full_answer_capacity_without_padding_or_clipping():
    assert n.band(49152) == 65536 and n.band(65536 - 128) == 65536
    assert n.band(49151) is None and n.band(65536 - 127) is None
    assert n.band(98304) == 131072 and n.band(196608) == 262144
    assert n.band(262145) is None


def test_prospective_exclusion_precedes_rendering_or_label_access():
    import hashlib

    rows = [dict(_id=str(i), context="doc" + str(i), answer="unused", length=55000) for i in range(3)]
    seen = []

    def measure(row):
        seen.append(row["_id"])
        assert "answer" not in row
        return row["length"], None

    excluded = {hashlib.sha256(b"doc0").hexdigest()}
    selected, _ = n.select_blind(rows, measure, excluded_documents=excluded)
    assert seen == ["1", "2"] and [r["_id"] for r, _ in selected[65536]] == ["1", "2"]
