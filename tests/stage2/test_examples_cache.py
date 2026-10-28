"""The stage-2 examples cache keeps every ``Example`` / ``Stage2Data`` field: each field set to a non-default value
survives the hot ``tokcache`` npz write -> read. A new field fails here until it is given a value below (and so
until the cache format carries it)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from kvt.data.base import Example
from kvt.train.base import Stage2Data

SET = {"id": "ex-7", "prefix": (11, 12, 13, 14, 15), "cont": (21, 22, 23), "thinking": True, "group": "multichat",
       "loss_rows": (False, True, True), "source_prefix": (31, 32, 33, 34, 35), "head": 2}
"""A non-default value of every Example field."""
VARIANTS = ({"thinking": None, "loss_rows": None, "source_prefix": None, "head": 0}, {"thinking": False},
            {"head": 5, "cont": (9,), "loss_rows": (True,)})


def _data() -> Stage2Data:
    every = [Example(**SET), *(Example(**{**SET, **v, "id": f"v{i}"}) for i, v in enumerate(VARIANTS))]
    return Stage2Data(kind="corpus", train=tuple(every[:2]), heldout=tuple(every[2:]), inputs_key="inp",
                      sha="sha", notes={"dropped_long": ["a", "b"], "part": {"n": 3}})


def test_every_field_has_a_non_default_value_here() -> None:
    fields = {f.name: f for f in dataclasses.fields(Example)}
    assert set(SET) == set(fields), f"Example fields without a round-trip value: {set(fields) - set(SET)}"
    for name, f in fields.items():
        if f.default is not dataclasses.MISSING:
            assert SET[name] != f.default, name
    assert {f.name for f in dataclasses.fields(Stage2Data)} == {"kind", "train", "heldout", "inputs_key", "sha",
                                                                 "notes"}


def test_examples_cache_write_read_keeps_every_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import fit, paths

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    want = _data()
    built: list[int] = []
    monkeypatch.setattr(fit, "_examples_key", lambda fi: "roundtrip")
    monkeypatch.setattr(fit, "_build_stage2_data", lambda fi: built.append(1) or want)
    first = fit.stage2_data(None)    # type: ignore[arg-type]  # builds and writes the npz
    again = fit.stage2_data(None)    # type: ignore[arg-type]  # read back from the npz
    assert built == [1] and (paths.tokcache_dir() / "examples-roundtrip.npz").is_file()
    assert first is want and again is not want
    for got, ref in zip((*again.train, *again.heldout), (*want.train, *want.heldout), strict=True):
        for f in dataclasses.fields(Example):
            assert getattr(got, f.name) == getattr(ref, f.name), (ref.id, f.name)
            assert type(getattr(got, f.name)) is type(getattr(ref, f.name)), (ref.id, f.name)
    assert again == want and fit.examples_summary(again) == fit.examples_summary(want)


def test_examples_summary_sees_each_scalar_field() -> None:
    from kvt import fit

    base = fit.examples_summary(_data())
    for name, value in (("head", 1), ("thinking", False), ("group", "g2"), ("id", "other"),
                        ("loss_rows", (True, True, True)), ("source_prefix", None), ("cont", (21, 22, 24))):
        ex = dataclasses.replace(Example(**SET), **{name: value})
        d = _data()
        assert fit.examples_summary(dataclasses.replace(d, train=(ex, *d.train[1:]))) != base, name
