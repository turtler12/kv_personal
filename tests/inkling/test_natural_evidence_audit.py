from scripts.inkling_natural_evidence_audit import fragments, inside


def test_literal_fragment_ranges_are_actual_document_substrings():
    text = "Prelude. Increased offshore demand raised prices in June. End."
    found = fragments("Increased offshore demand raised prices.", text)
    assert found and found[0]["literal"] == "Increased offshore demand raised prices"
    for row in found:
        a, b = row["chars"]
        assert text[a:b] == row["literal"]
    assert fragments("Unrelated counterfactual explanations", text) == []


def test_coverage_requires_whole_fragment_and_accepts_contiguous_ranges():
    assert inside([10, 20], [[0, 15], [15, 30]])
    assert not inside([10, 20], [[0, 15], [16, 30]])
    assert not inside([10, 20], [[11, 20]])
