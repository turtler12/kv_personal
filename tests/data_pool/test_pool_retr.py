"""kvt.data.pool with the retrieval family (configs/pools/generic-mix-v1-retr.toml) on a toy tokenizer (CPU, no real
data): 6-family interleave with key order == file order, the 5 generic-mix families' docs equal to the 5-family rule's,
retrieval docs = one haystack + densely inserted records reaching doc_tokens, excluded haystacks never used,
deterministic; generic-mix-v1's rule is untouched."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_globals
from kvt.data import pool as P
from kvt.data import retrieval_gen as RG
from kvt.data.sources import PoolSource, read_pin
from kvt.store.atomic import sha256_bytes


class ToyTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text.split())


def _pin(hot: Path, pin: str, file: str, rows: list[dict[str, object]]) -> None:
    base = hot / paths.data_rel(pin)
    base.mkdir(parents=True, exist_ok=True)
    payload = P.encode_rows(rows)
    (base / file).write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": pin, "files": [{"path": file, "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "test", "provenance": {"test": True}}))


def test_retr_rule_shipped() -> None:
    v1, retr = P.load_rule(), P.load_rule("generic-mix-v1-retr")
    assert v1.retrieval is None and "retrieval" not in v1.provenance()
    assert retr.families == (*v1.families, "retrieval") and retr.units == v1.units
    assert (retr.doc_tokens, retr.joiner, retr.max_chars) == (v1.doc_tokens, v1.joiner, v1.max_chars)
    assert retr.docs_per_family * 6 >= 232 and set(P.load_rules()) >= {"generic-mix-v1", "generic-mix-v1-retr"}


def test_retrieval_pool_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hot = tmp_path / "hot"
    monkeypatch.setenv("KVT_HOT", str(hot))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    rows: list[dict[str, object]] = []
    for key, fam in (("code", "code"), ("dialogue", "dialogue"), ("web", "web"), ("openthoughts", "puzzle"),
                     ("kk", "puzzle"), ("fld", "puzzle"), ("chat", "chat")):
        n = 4 * 9 if fam != "puzzle" else 2 * 9
        rows += [{"key": key, "family": fam, "source": key, "uid": f"{key}:{i}", "text": " ".join(["t"] * 600),
                  **({"license": "mit"} if key == "code" else {})} for i in range(n)]
    _pin(hot, P.load_rule().units, "units.jsonl", rows)
    para = "The river delta formed over many centuries. Sediment builds new land every year.\n"
    hay = [{"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:{i}", "group": f"fineweb:{i}",
            "side": ("stream", "selfstudy")[i % 3 == 2], "text": para * 600} for i in range(12)]
    _pin(hot, "hay-fixture", "units.jsonl", hay)
    _pin(hot, "ss-fixture", "contexts.jsonl", [{"id": "web:fineweb:0#0", "family": "web", "context": "x", "fill": {}},
                                               {"id": "retrieval:fineweb:1#0", "family": "retrieval", "context": "x",
                                                "fill": {"question": "q"}}])
    _pin(hot, "pool-fixture", "pool-fixture.jsonl", [{"id": "p", "parts": ["fineweb:3"], "text": "x"}])
    base = P.load_rule("generic-mix-v1-retr")
    rule = replace(base, doc_tokens=4000, docs_per_family=4,
                   retrieval={**dict(base.retrieval or {}), "haystack_pin": "hay-fixture",
                              "exclude_prompt_pins": ["ss-fixture"], "exclude_pool_pins": ["pool-fixture"]})
    tok = {"model": "toy", "id": "toy@0", "fingerprint": "0"}
    out = P.build("retr-test", ToyTok(), tok, rule)
    assert P.build("retr-test", ToyTok(), tok, rule)["sha256"] == out["sha256"]          # deterministic
    man, _sha, pool = read_pin("retr-test")
    assert [r["family"] for r in pool] == list(rule.families) * 4 and all("facts" not in r for r in pool)
    side = json.loads((hot / paths.data_rel("retr-test") / "retrieval_docs.json").read_text())
    retr = [r for r in pool if r["family"] == "retrieval"]
    used = [r["parts"][0] for r in retr]
    assert not {"fineweb:0", "fineweb:1", "fineweb:3"} & set(used)                    # excluded docs
    assert all(int(u.split(":")[1]) % 3 != 2 for u in used)                          # stream side only
    for r, s in zip(retr, side, strict=True):
        assert r["n_tokens"] >= 4000 and s["id"] == r["id"]
        lo, hi = rule.retrieval["density_tokens_per_record"]
        assert lo <= s["density_tokens_per_record"] <= hi and s["records"] >= 4000 // hi
        assert len({g["subtype"] for g in s["groups"]}) == min(4, len(s["groups"]))
        assert all(o < len(r["text"]) for o in s["offsets"])
        assert not any(b in r["text"].lower() for b in RG.BANNED if b not in ("needle", "haystack"))
    five = P.pool_rows(P.read_units(rule.units)[1], lambda t: len(t.split()),
                       replace(P.load_rule(), doc_tokens=4000, docs_per_family=4))
    for f in P.load_rule().families:
        assert [r["text"] for r in pool if r["family"] == f] == [r["text"] for r in five if r["family"] == f]
    _p, ranked = PoolSource(load_globals().docs, None)._ranked("retr-test", 160000)  # type: ignore[arg-type]
    assert [r.row for r in ranked] == list(range(24))
    assert man["provenance"]["retrieval_build"]["excluded_total"] == 3
    assert Counter(r["family"] for r in pool[:12]) == {f: 2 for f in rule.families}
