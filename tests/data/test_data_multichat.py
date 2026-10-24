"""The multichat family's rules (kvt/data/multichat.py; D43): the conversation filters, and the stage-2 row rule --
history bins spread evenly, at most 3 rows per conversation (one per bin), the 50/50 follow-up / refer-back split,
seeded and recorded draws, the follow-up = the conversation's own next user turn. CPU only, no tokenizer (the counts
are injected)."""

from __future__ import annotations

import re
from collections import Counter

import pytest

from kvt.data import multichat as MC


def conv(n_ex: int, size: int = 400, uid: str = "u") -> dict[str, object]:
    msgs = []
    for i in range(n_ex):
        msgs.append({"role": "user", "content": f"question {i} about topic {uid} " + f"q{i}w{uid} " * (size // 8)})
        msgs.append({"role": "assistant", "content": f"answer {i} " + " ".join(f"a{i}x{j}{uid}" for j in range(size))})
    return {"uid": uid, "source": "wildchat-4.8m", "model": "m", "messages": msgs}


def test_ordinal() -> None:
    assert [MC.ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 101, 111)] == \
        ["1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "101st", "111th"]


def test_filters() -> None:
    ok = conv(4, 2000)["messages"]
    f = MC.filter_conv
    assert f(ok, language="English", flagged=False) is None
    assert f(ok[:2], language="English", flagged=False) == "shape"            # one user turn
    assert f(ok[:3], language="English", flagged=False) == "shape"            # ends with a user turn
    assert f([ok[1], *ok[:3]], language="English", flagged=False) == "shape"  # opens with the assistant
    assert f(ok, language="Russian", flagged=False) == "language"
    arabic = [dict(m) for m in ok]
    arabic[0]["content"] = "مرحبا " * 2000
    assert f(arabic, language="English", flagged=False) == "language"
    assert f(ok, language="English", flagged=True) == "moderation"
    empty = [dict(m) for m in ok]
    empty[2]["content"] = "  "
    assert f(empty, language="English", flagged=False) == "empty_message"
    auto = [dict(m) for m in ok]
    auto[0]["content"] = "CONSTRAINTS:\n\n1. ~100k word limit " + auto[0]["content"]
    assert f(auto, language="English", flagged=False) == "autogpt"
    assert f(conv(2, 50)["messages"], language="English", flagged=False) == "short"
    echo = [dict(m) for m in ok]     # the last answer echoes the whole transcript
    echo[-1]["content"] = "\n".join(m["content"] for m in ok) * 2
    assert f(echo, language="English", flagged=False) == "one_paste"   # cheapest first: one paste before 13-grams
    assert MC.degeneracy(echo)[1] >= MC.ECHO_MAX                         # (the 13-gram rule drops it too)
    loop = [{"role": m["role"], "content": "the same answer again and again " * 600} for m in ok]
    assert f(loop, language="English", flagged=False) == "degenerate"
    paste = [dict(m) for m in ok]
    paste[0]["content"] = " ".join(f"p{j}" for j in range(30000))
    assert f(paste, language="English", flagged=False) == "one_paste"
    junk = [dict(m) for m in ok]
    junk[1]["content"] += " 0." + "0112359550561797752808988764044943820224719101123595505617977528089887640449438202247" * 300
    assert f(junk, language="English", flagged=False) == "junk"


def _rows(convs: list[dict[str, object]], n: int, budget: int = 32000):  # noqa: ANN202
    def htok(msgs):  # noqa: ANN001, ANN202
        return sum(len(m["content"]) for m in msgs) // 4
    return MC.stage2_rows(convs, n, history_tokens=htok, prompt_tokens=lambda m, a: htok(m) + len(a) // 4 + 20,
                          plain=lambda t: True, budget=budget, log=lambda _s: None)


def test_stage2_rows_rule() -> None:
    convs = [conv(40, 300, uid=f"c{i}") for i in range(120)]     # >= 276 / 3 conversations
    rows, counts = _rows(convs, 276)
    assert len(rows) == 276 and counts["needs_per_bin"] == [56, 55, 55, 55, 55]
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == 276 and all(re.fullmatch(r"multichat:c\d+#\d+", i) for i in ids)
    per_conv = Counter(i.split("#")[0] for i in ids)
    assert max(per_conv.values()) <= MC.MAX_ROWS_PER_CONV
    kinds = Counter(r["fill"]["kind"] for r in rows)
    assert kinds == {"followup": 138, "refer": 138}
    assert [r["fill"]["kind"] for r in rows[:4]] == ["followup", "refer", "followup", "refer"]
    by_id = {c["uid"]: c for c in convs}
    for r in rows:
        k = int(r["fill"]["cut"])
        c = by_id[r["id"].split(":", 1)[1].rsplit("#", 1)[0]]
        assert r["messages"] == c["messages"][: 2 * k] and r["context"] == "" and r["family"] == "multichat"
        assert r["messages"][-1]["role"] == "assistant"
        lo, hi = MC.BINS[r["_meta"]["bin"]]
        assert lo <= r["_meta"]["history_tokens"] < hi
        if r["fill"]["kind"] == "followup":
            assert r["fill"]["ask"] == c["messages"][2 * k]["content"].strip() and r["fill"]["refer"] == ""
        else:
            j = int(r["fill"]["turn"])
            assert 1 <= j <= k
            text = dict(MC.REFER_TEMPLATES)[r["fill"]["refer"]]
            assert r["fill"]["ask"] == text.format(nth=MC.ordinal(j))
    # round robin over the bins in file order
    assert [r["_meta"]["bin"] for r in rows[:10]] == [0, 1, 2, 3, 4] * 2
    # one row per (conversation, bin)
    assert len({(r["id"].split("#")[0], r["_meta"]["bin"]) for r in rows}) == 276


def test_stage2_rows_seeded() -> None:
    convs = [conv(40, 300, uid=f"c{i}") for i in range(80)]
    a, _ = _rows(convs, 60)
    b, _ = _rows(list(reversed(convs)), 60)      # input order does not matter: conversations in hashed order
    assert a == b


def test_stage2_rows_shortfall_raises() -> None:
    with pytest.raises(RuntimeError, match="short of rows"):
        _rows([conv(3, 100, uid="x")], 10)
