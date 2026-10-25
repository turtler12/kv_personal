"""kvt.data.pool: the per-tokenizer generic-mix build rule on toy tokenizers (CPU, no real data).

* the cut: a doc is the shortest run of consecutive units whose JOINED text reaches the target in the given count;
* per-tokenizer pools take the same units in the same order and differ only in where docs are cut;
* the end-to-end pin (``build``): 240 docs, 48 per family, every doc >= 32768 tokens of its tokenizer, keys in file
  order (40 per family in the first 200).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_globals
from kvt.data import pool as P
from kvt.data.sources import PoolSource, read_pin

RULE = P.load_rule()


def rule(target: int, per_family: int = 48) -> P.PoolRule:
    return replace(RULE, doc_tokens=target, docs_per_family=per_family)


def words(text: str) -> int:
    return len(text.split())


def chars4(text: str) -> int:          # a second "tokenizer": 1 token per 4 chars
    return (len(text) + 3) // 4


def units(key: str, n: int, size: Sequence[int] | int, source: str | None = None) -> list[P.Unit]:
    sizes = [size] * n if isinstance(size, int) else list(size)
    return [P.Unit(key=key, uid=f"{key}:{i}", source=source or key, text=" ".join([f"w{i}"] * s))
            for i, s in enumerate(sizes)]


def test_pack_cuts_at_the_first_unit_reaching_the_target() -> None:
    us = units("code", 10, [3, 4, 2, 5, 1, 9, 2, 2, 2, 2])
    docs = P.pack(us, words, 10, rule(8))
    assert [d["parts"] for d in docs] == [["code:0", "code:1", "code:2"], ["code:3", "code:4", "code:5"],
                                          ["code:6", "code:7", "code:8", "code:9"]]
    assert [d["n_tokens"] for d in docs] == [9, 15, 8]
    for d in docs:   # minimal: dropping the last part falls below the target
        assert words(d["text"]) == d["n_tokens"] >= 8
        assert sum(words(u.text) for u in us if u.uid in d["parts"][:-1]) < 8


def test_pack_gates_on_the_unit_sum_and_counts_the_joined_text() -> None:
    # under chars4 the joined text has MORE tokens than its parts' sum (the joiner counts). Units are added while
    # their own counts sum below the target; the exact joined count decides from there; at the end of the source the
    # joined count alone decides, and a tail that falls short is left out.
    us = units("web", 5, 7)                                 # "w0 w0 ..." = 20 chars -> 5 tokens each
    docs = P.pack(us, chars4, 5, rule(11))
    assert all(chars4(d["text"]) == d["n_tokens"] >= 11 for d in docs)
    assert [len(d["parts"]) for d in docs] == [3, 2]   # 5 + 5 < 11 -> a third unit; the 2-unit tail joins to 11
    assert [len(d["parts"]) for d in P.pack(us[:4], chars4, 5, rule(11))] == [3]   # 1-unit tail: 5 < 11
    assert P.pack(us[:1], chars4, 5, rule(11)) == []


def test_truncate_cuts_at_a_space() -> None:
    assert P.truncate("aaaa bbbb cccc", 12) == "aaaa bbbb"
    assert P.truncate("x" * 20, 12) == "x" * 12
    assert P.truncate("short", 12) == "short"
    assert (RULE.doc_tokens, RULE.docs_per_family, RULE.max_chars, RULE.joiner) == (32768, 48, 6 * 32768, "\n\n")


def toy_units(rng_sizes: int = 7) -> dict[str, list[P.Unit]]:
    out = {}
    for j, key in enumerate(("code", "dialogue", "web", "openthoughts", "kk", "fld", "chat")):
        sizes = [3 + (i * (j + rng_sizes)) % 11 for i in range(120)]
        out[key] = units(key, len(sizes), sizes, source={"web": "fineweb"}.get(key))
    return out


def test_tokenizers_differ_only_in_cut_points() -> None:
    us = toy_units()
    a = P.pool_rows(us, words, rule(30, 4))
    b = P.pool_rows(us, chars4, rule(30, 4))
    for rows, count in ((a, words), (b, chars4)):
        assert [r["family"] for r in rows] == [RULE.families[i % 5] for i in range(20)]
        assert [r["row"] for r in rows] == list(range(20))
        assert all(count(r["text"]) == r["n_tokens"] >= 30 for r in rows)
        keys = [RULE.key(r["row"], r["id"], r["text"]) for r in rows]
        assert keys == sorted(keys)
        # per source: the docs' parts, in doc order, are a PREFIX of that source's units (same units, same order)
        by_src: dict[str, list[str]] = {}
        for r in rows:
            by_src.setdefault(r["parts"][0].split(":")[0], []).extend(r["parts"])
        for key, parts in by_src.items():
            assert parts == [u.uid for u in us[key][:len(parts)]]
    assert [r["parts"] for r in a] != [r["parts"] for r in b]          # the cut points do differ
    assert Counter(r["source"] for r in a if r["family"] == "puzzle") == {"openthoughts": 2, "kk": 1, "fld": 1}


def test_a_family_that_runs_out_is_refused() -> None:
    us = toy_units()
    us["dialogue"] = us["dialogue"][:3]
    with pytest.raises(RuntimeError, match="dialogue"):
        P.pool_rows(us, words, rule(30, 4))


class ToyTok:
    """``encode`` = whitespace words (stands in for a tokenizer in ``build``)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text.split())


def write_units_pin(hot: Path, rows: list[dict[str, object]]) -> None:
    from kvt.store.atomic import sha256_bytes

    base = hot / paths.data_rel(RULE.units)
    base.mkdir(parents=True)
    payload = P.encode_rows(rows)
    (base / "units.jsonl").write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": RULE.units, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "test", "provenance": {"test": True}}))


def test_build_writes_a_full_pool_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hot = tmp_path / "hot"
    monkeypatch.setenv("KVT_HOT", str(hot))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    rows: list[dict[str, object]] = []
    for key, fam in (("code", "code"), ("dialogue", "dialogue"), ("web", "web"), ("openthoughts", "puzzle"),
                     ("kk", "puzzle"), ("fld", "puzzle"), ("chat", "chat")):
        n = 48 * 9 if fam != "puzzle" else 17 * 9
        rows += [{"key": key, "family": fam, "source": key, "uid": f"{key}:{i}", "text": " ".join(["t"] * 4000),
                  **({"license": "mit"} if key == "code" else {})} for i in range(n)]
    write_units_pin(hot, rows)
    out = P.build("generic-mix-v1-test", ToyTok(), {"model": "toy", "id": "toy@0", "fingerprint": "0"}, RULE)
    man, _sha, pool = read_pin("generic-mix-v1-test")
    assert len(pool) == 240 and Counter(r["family"] for r in pool) == {f: 48 for f in RULE.families}
    assert min(r["n_tokens"] for r in pool) >= RULE.doc_tokens and all(len(r["parts"]) == 9 for r in pool)
    assert man["provenance"]["count_tokenizer"]["model"] == "toy" and out["strata"]["code"]["docs"] == 48
    # the stage-1 reader takes it: key order == file order, 40 per family in the first 200
    _pin, ranked = PoolSource(load_globals().docs, None)._ranked("generic-mix-v1-test", 160000)  # type: ignore[arg-type]
    assert [r.row for r in ranked] == list(range(240))
    assert Counter(r.family for r in ranked[:200]) == {f: 40 for f in RULE.families}


def test_a_missing_pin_says_how_to_get_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pool build of the rule that is not on hot disk names its build command (round 9: the Qwen3.5 pair's
    ``generic-mix-v1-qwen3.5`` was never pushed to durable); any other pin says to restore it."""
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    with pytest.raises(FileNotFoundError, match=r"python -m kvt\.data\.pool build generic-mix-v1-qwen3\.5 .*qwen3\.5-4b"
                       r"|qwen3\.5-4b.*python -m kvt\.data\.pool build generic-mix-v1-qwen3\.5"):
        read_pin("generic-mix-v1-qwen3.5")
    with pytest.raises(FileNotFoundError, match="restore it from the durable root"):
        read_pin("no-such-pin")
