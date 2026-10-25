"""kvt.data.pool natural mode (configs/pools/longdoc-v1.toml) on a toy tokenizer (CPU, no real data).

* the head cut: the head of a doc through the word holding its n-th token, extended until it counts >= n; None when
  the whole doc is shorter (eligibility = natural length >= doc_tokens);
* per family the first eligible units (rotating sources, only the rule's sides), shortfalls reported not raised, rows
  interleaved in proportion to the docs each family has (equal counts = the packed mode's families[i % n]);
* doc_tokens = "L1" resolves to min(context_max) of the pair the build serves (Mistral: 262144);
* the end-to-end pin: key order == file order, nested stage-1 doc sets (25 x L1 within 200 x 32k) through the stage-1
  reader with family quotas; a missing units pin is a clear error (build and the pool pin's hint);
* the packed rule (generic-mix-v1) and its provenance are untouched.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_globals
from kvt.config.schema import DocSetConfig
from kvt.data import pool as P
from kvt.data.sources import PoolSource, read_pin
from kvt.store.atomic import sha256_bytes

RULE = P.load_rule("longdoc-v1")


def words(text: str) -> int:
    return len(text.split())


def word_offsets(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in re.finditer(r"\S+", text)]


def word_cut(text: str, n: int) -> tuple[str, int] | None:
    return P.head_cut(text, n, words, word_offsets)


class ToyTok:
    """A fast tokenizer stand-in: one token per whitespace word, with offsets."""

    is_fast = True

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text.split())

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False
                 ) -> dict[str, list]:
        return {"input_ids": self.encode(text), "offset_mapping": word_offsets(text)}


def doc(key: str, i: int, n_words: int, side: str = "stream") -> dict[str, object]:
    """A units row in the longdoc-units-v1 schema (kvt/data/longdoc.py LongDoc.row: family, no source key)."""
    text = "  " + " ".join(f"{key}{i}w{j}" for j in range(n_words)) + "\n"
    return {"family": key, "source": {"books": "pg19"}.get(key, key), "dataset": "toy@0", "uid": f"{key}:{i}",
            "group": f"{key}:{i}", "side": side, "n_tokens": n_words + 1, "n_chars": len(text),
            "meta": TOY_META[key], "text": text}


# the licence fields as longdoc-units-v1 really holds them: code rows a list of the repo's licences, books / dialogue
# rows none (dialogue: the dataset-level licence in the units manifest's provenance.sources; PG19 mirror: none stated)
TOY_META = {"code": {"licenses": ["mit", "apache-2.0"], "repo": "o/r"}, "books": {"title": "t"},
            "dialogue": {"days": 1}}
TOY_SOURCES = {"code": {"dataset": "toy@0"}, "books": {"dataset": "toy@0", "split": "train"},
               "dialogue": {"dataset": "toy@0", "license": "cc-by-4.0"}}


def units_of(rows: list[dict[str, object]]) -> dict[str, list[P.Unit]]:
    out: dict[str, list[P.Unit]] = {}
    for r in rows:
        f = str(r["family"])
        out.setdefault(f, []).append(P.Unit(key=f, uid=str(r["uid"]), source=str(r["source"]), text=str(r["text"]),
                                            license="x", side=str(r["side"])))
    return out


def test_shipped_rule() -> None:
    assert (RULE.mode, RULE.units, RULE.families, RULE.sides, RULE.doc_tokens_rule) == (
        "natural", "longdoc-units-v1", ("code", "books", "dialogue"), ("stream",), "L1")
    assert RULE.builds == {"longdoc-v1-mistral-128b": "mistral-128b"} and RULE.docs_per_family == 96
    rule, pairs = P.resolve_doc_tokens(RULE, "longdoc-v1-mistral-128b")
    assert rule.doc_tokens == 262144 and pairs == ["ministral-3b__mistral-128b"]
    packed = P.load_rule()
    assert packed.mode == "packed" and not packed.natural and "mode" not in packed.provenance()
    assert set(P.load_rules()) >= {"generic-mix-v1", "generic-mix-v1-retr", "longdoc-v1"}


def test_head_cut() -> None:
    text = "  a bb ccc dddd eeeee  "
    assert word_cut(text, 3) == ("a bb ccc", 3)
    assert word_cut(text, 5) == ("a bb ccc dddd eeeee", 5)
    assert word_cut(text, 6) is None                       # natural length 5 < 6: not eligible
    long = " ".join(f"w{i}" for i in range(5000))
    assert word_cut(long, 4000) == (" ".join(f"w{i}" for i in range(4000)), 4000)
    assert P.head_cut(long, 4000, words, word_offsets, probe=1) == word_cut(long, 4000)   # probe doubled

    def chars2(t: str) -> int:   # a counter that re-tokenizes the edge word: 1 token per 2 chars
        return (len(t) + 1) // 2

    def offs2(t: str) -> list[tuple[int, int]]:
        return [(i, min(i + 2, len(t))) for i in range(0, len(t), 2)]

    head, k = P.head_cut("abcd efgh ijkl", 3, chars2, offs2)   # token 3 ends inside "efgh": cut at its end
    assert (head, k) == ("abcd efgh", 5)
    assert P.head_cut("abcd efgh ijkl", 8, chars2, offs2) is None


def test_natural_docs_eligibility_rotation_sides_and_shortfall() -> None:
    rows = [doc("code", 0, 5), doc("code", 1, 20), doc("code", 2, 30, side="selfstudy"), doc("code", 3, 12),
            doc("books", 0, 50), doc("dialogue", 0, 9)]
    rule = replace(RULE, doc_tokens=10, docs_per_family=2)
    fam, scan = P.natural_docs(units_of(rows), word_cut, rule)
    assert [d["parts"] for d in fam["code"]] == [["code:1"], ["code:3"]]      # code:0 short, code:2 the other side
    assert [d["n_tokens"] for d in fam["code"]] == [10, 10] and fam["code"][0]["text"].startswith("code1w0 ")
    assert fam["code"][0]["natural_chars"] == len(str(rows[1]["text"]).strip())
    assert scan["code"] == {"wanted": 2, "found": 2, "scanned": 3, "candidates": 3}
    assert scan["books"]["found"] == 1 and scan["dialogue"] == {"wanted": 2, "found": 0, "scanned": 1,
                                                                 "candidates": 1}
    # sources rotate within a family; a source that runs dry is skipped
    two = replace(rule, families=("code",), sources={"code": ("code", "books")}, docs_per_family=3)
    got, _ = P.natural_docs(units_of(rows), word_cut, two)
    assert [d["parts"][0] for d in got["code"]] == ["code:1", "books:0", "code:3"]
    with pytest.raises(ValueError, match="without a side"):
        P.natural_docs({"code": [P.Unit("code", "code:9", "code", "x " * 20)]}, word_cut, rule)


def test_proportional_order() -> None:
    fams = ("code", "books", "dialogue")
    assert P.proportional_order({f: 4 for f in fams}, fams) == [fams[i % 3] for i in range(12)]
    order = P.proportional_order({"code": 6, "books": 3, "dialogue": 0}, fams)
    assert order == ["code", "books", "code", "code", "books", "code", "code", "books", "code"]
    assert P.proportional_order({"code": 0}, fams) == []


def _pin(hot: Path, pin: str, rows: list[dict[str, object]]) -> None:
    base = hot / paths.data_rel(pin)
    base.mkdir(parents=True, exist_ok=True)
    payload = P.encode_rows(rows)
    (base / "units.jsonl").write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": pin, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "test", "provenance": {"test": True, "sources": TOY_SOURCES}}))


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return tmp_path / "hot"


TOK = {"model": "toy", "id": "toy@0", "fingerprint": "0"}


def test_missing_units_pin_is_a_clear_error(hot: Path) -> None:
    with pytest.raises(FileNotFoundError, match="longdoc-units-v1.*not built yet"):
        P.build("longdoc-v1-mistral-128b", ToyTok(), TOK, RULE)
    with pytest.raises(FileNotFoundError, match=r"python -m kvt\.data\.pool build longdoc-v1-mistral-128b --rule "
                       r"longdoc-v1.*cannot be built yet.*longdoc-units-v1"):
        read_pin("longdoc-v1-mistral-128b")
    with pytest.raises(SystemExit):
        P.main(["build", "longdoc-v1-mistral-128b", "--rule", "longdoc-v1", "--cache-dir", str(hot)])


class NoCache:
    def __init__(self, *_a: object) -> None:
        pass

    def get(self, row: int, text: str) -> None:
        return None

    def put(self, row: int, text: str, n: int) -> None:
        pass

    def flush(self) -> None:
        pass


def test_build_end_to_end_nested_doc_sets(hot: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A toy build at doc_tokens 64: every row is one unit's head reaching 64 tokens, key order == file order, and the
    stage-1 reader's 25-doc quota set (9 / 8 / 8 at 64 tokens) is the first 25 rows and lies within the 200-doc set
    (72 / 64 / 64 at 16 tokens), each doc the head of the same unit."""
    rows: list[dict[str, object]] = []
    for key in ("code", "books", "dialogue"):
        rows += [doc(key, i, 40 if i % 7 == 3 else 80 + i) for i in range(120)]       # every 7th unit too short
        rows += [doc(key, 900 + i, 200, side="selfstudy") for i in range(5)]
    _pin(hot, RULE.units, rows)
    rule = replace(RULE, doc_tokens=64, doc_tokens_rule=None)
    out = P.build("longdoc-v1-mistral-128b", ToyTok(), TOK, rule)
    man, _sha, pool = read_pin("longdoc-v1-mistral-128b")
    assert len(pool) == 288 and Counter(r["family"] for r in pool) == {f: 96 for f in RULE.families}
    assert [r["family"] for r in pool] == [RULE.families[i % 3] for i in range(288)]
    assert all(r["n_tokens"] == 64 == words(r["text"]) and len(r["parts"]) == 1 for r in pool)
    assert not {p for r in pool for p in r["parts"]} & {f"{k}:{900 + i}" for k in RULE.families for i in range(5)}
    assert man["provenance"]["mode"] == "natural" and man["provenance"]["shortfalls"] == {}
    # licences as the real pin records them: code meta.licenses (joined), dialogue the manifest's dataset licence,
    # books none (counted as unrecorded)
    assert man["provenance"]["licenses"] == {"apache-2.0+mit": 96, "cc-by-4.0": 96}
    assert man["provenance"]["licenses_unrecorded"] == 96
    assert out["strata"]["code"]["scanned"] == next(n for n in range(1, 121) if sum(i % 7 != 3 for i in range(n)) == 96)
    sel = load_globals().docs
    monkeypatch.setattr("kvt.data.sources.TokCache", NoCache)
    monkeypatch.setattr("kvt.data.sources.tok_fingerprint", lambda tok: TOK["fingerprint"])   # the toy's (no HF API)

    def docset(n: int, ctx: int, fam: dict[str, int]):   # noqa: ANN202
        cfg = DocSetConfig(source="pool", name="longdoc-v1-mistral-128b", families=fam, n_train=n, n_select=0,
                           context_len=ctx, stride=16, scan_limit=160000, token_cap=0)
        return PoolSource(sel, None).select(cfg, ToyTok(), (7,))   # type: ignore[arg-type]

    small = docset(25, 64, {"code": 9, "books": 8, "dialogue": 8})
    big = docset(200, 16, {"code": 72, "books": 64, "dialogue": 64})
    assert [d.id for d in small.train] == [r["id"] for r in pool[:25]]
    assert {d.id for d in small.train} <= {d.id for d in big.train}
    assert all(len(d.ids) == 64 and d.ids[0] == 7 for d in small.train)
    assert all(len(d.ids) == 16 for d in big.train)


def test_shortfall_is_reported_and_rows_follow_the_shares(hot: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [doc("code", i, 100) for i in range(12)] + [doc("books", i, 100) for i in range(6)]
    _pin(hot, RULE.units, rows)
    rule = replace(RULE, doc_tokens=50, doc_tokens_rule=None, docs_per_family=12)
    out = P.build("longdoc-v1-mistral-128b", ToyTok(), TOK, rule)
    assert out["shortfalls"] == {"books": {"wanted": 12, "found": 6}, "dialogue": {"wanted": 12, "found": 0}}
    _man, _sha, pool = read_pin("longdoc-v1-mistral-128b")
    assert [r["family"] for r in pool] == P.proportional_order({"code": 12, "books": 6}, RULE.families)
    assert out["strata"]["dialogue"]["docs"] == 0 and out["strata"]["dialogue"]["tokens_min_max"] == []
