import pytest

from scripts.inkling_fresh_panels import choose


def row(uid, doc, stratum="a", context=None):
    return dict(
        id=uid, doc=doc, context=context or uid, history=[], question="q", options=[], meta={"panel_stratum": stratum}
    )


def test_selection_is_disjoint_and_deterministic():
    rows = [row("old", "excluded"), row("1", "one"), row("2", "one"), row("3", "three"), row("4", "four")]
    docs = {"excluded"}
    inputs = set()
    first = choose(rows, {"a": 2}, docs, inputs, 42)
    assert len(first) == 2 and len({r["doc"] for r in first}) == 2
    assert all(r["doc"] != "excluded" for r in first)
    assert first == choose(list(reversed(rows)), {"a": 2}, {"excluded"}, set(), 42)
    second = choose(rows, {"a": 1}, docs, inputs, 43)
    assert not {r["doc"] for r in first} & {r["doc"] for r in second}


def test_duplicate_content_cannot_cross_panels():
    rows = [row("a", "a", context="same"), row("b", "b", context="same")]
    with pytest.raises(ValueError, match="insufficient"):
        choose(rows, {"a": 2}, set(), set(), 42)


def test_missing_stratum_fails_closed():
    with pytest.raises(ValueError, match="missing 1"):
        choose([row("a", "a")], {"b": 1}, set(), set(), 42)
