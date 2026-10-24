"""The multichat family of the stage-1 pools (configs/pools/generic-mix-v3.toml; kvt/data/pool.py
``multichat_units``; D43): one whole conversation per doc, rendered as the BUILD model's multi-turn chat
(``kvt.models.chat.unit_text``, the layout ``tests/models/test_chat_multiturn.py`` pins against every vendored
template), the longest conversations first, special-token conversations dropped and counted; the five v2 families'
docs unchanged; the stage-2 builder's stage-1 exclusion reads the multichat parts; the plan-time guard tells a
multi-turn layout apart (Qwen3.5 vs Qwen3.8). CPU only, toy tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.validate import pool_multichat, same_chat_conversations, same_chat_units
from kvt.data import pool as P
from kvt.data.sources import read_pin
from kvt.models import chat
from kvt.models.chat import Message as M

V2, V3 = P.load_rule("generic-mix-v2"), P.load_rule("generic-mix-v3")


class ToyTok:
    """``encode`` = whitespace words; a word holding ``<|im_start|>`` is the special id 7."""

    all_special_ids = (7,)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [7 if "<|im_start|>" in w else 0 for w in text.split()]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["<|im_start|>" for _ in ids]


def write_pin(hot: Path, pin: str, rows: list[dict[str, object]]) -> None:
    from kvt.store.atomic import sha256_bytes

    base = hot / paths.data_rel(pin)
    base.mkdir(parents=True)
    payload = P.encode_rows(rows)
    (base / "units.jsonl").write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": pin, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "test", "provenance": {"test": True}}))


def base_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, fam in (("code", "code"), ("dialogue", "dialogue"), ("web", "web"), ("openthoughts", "puzzle"),
                     ("kk", "puzzle"), ("fld", "puzzle")):
        n = 48 * 9 if fam != "puzzle" else 17 * 9
        rows += [{"key": key, "family": fam, "source": key, "uid": f"{key}:{i}", "text": " ".join(["t"] * 4000)}
                 for i in range(n)]
    rows += [{"key": "chat", "family": "chat", "source": "am-qwen3", "uid": f"am:x:{i}",
              "text": (f"<|im_start|>user\nQ {i}?<|im_end|>\n<|im_start|>assistant\n<think>\nR {i}.\n</think>\n\n"
                       f"A {i}.{' ok' * 1000}<|im_end|>")} for i in range(48 * 40)]
    return rows


def conversations(n: int = 80, bad: int = 7) -> list[dict[str, object]]:
    out = []
    for i in range(n):
        msgs = []
        for j in range(2 + i % 10):       # 2..11 exchanges of ~8,000 words: 5+ exchanges reach 32,768 tokens
            msgs += [{"role": "user", "content": f"Question {i}.{j} " + " ".join(["u"] * 4000)},
                     {"role": "assistant", "content": f"Answer {i}.{j} " + " ".join(["a"] * 4000)}]
        if i == bad:
            msgs[2]["content"] += " <|im_start|>"
        uid = f"wildchat:{i}"
        out.append({"key": "multichat", "uid": uid, "group": uid, "source": "wildchat-4.8m", "model": "gpt",
                    "license": "ODC-BY", "messages": msgs, "chars": sum(len(m["content"]) for m in msgs),
                    "user_turns": len(msgs) // 2, "redacted": False})
    return out


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "hot"
    monkeypatch.setenv("KVT_HOT", str(h))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    write_pin(h, "generic-mix-units-v1", base_rows())
    write_pin(h, "wildchat-multichat-units-v1", conversations())
    return h


def test_rule_is_v2_plus_multichat() -> None:
    assert V3.families == (*V2.families, "multichat") and V3.sources["multichat"] == ("multichat",)
    assert dict(V3.multichat or {}) == {"units": "wildchat-multichat-units-v1", "order": "longest"}
    for k in ("units", "docs_per_family", "doc_tokens", "joiner", "max_chars", "selection", "chat_render"):
        assert getattr(V3, k) == getattr(V2, k), k
    assert {f: V3.sources[f] for f in V2.families} == dict(V2.sources)
    assert set(V3.builds) == {f"generic-mix-v3-{b}" for b in ("qwen3", "qwen3.5", "qwen3.8", "gemma4", "mistral-128b",
                                                              "glm5.3")}
    assert V3.provenance()["multichat"]["rule"] == P.MULTICHAT_RULE
    assert set(V3.builds) <= pool_multichat() and set(P.load_rule("generic-mix-v4").builds) <= pool_multichat()


@pytest.mark.parametrize(("name", "opts"), [("qwen3", {}), ("gemma4", {}), ("mistral3", {}), ("qwen3_8",
                                                                                              {"reasoning_effort": "xhigh"})])
def test_one_conversation_per_doc_in_the_build_format_longest_first(hot: Path, name: str, opts: dict) -> None:
    fmt = chat.chat_format(name, opts)
    tokinfo = {"model": "toy", "id": "toy@0", "fingerprint": "0"}
    P.build("pool-v3", ToyTok(), tokinfo, V3, fmt=fmt)
    P.build("pool-v2", ToyTok(), tokinfo, V2, fmt=fmt)
    man, _sha, rows = read_pin("pool-v3")
    _m2, _s2, rows2 = read_pin("pool-v2")
    convs = {c["uid"]: c for c in conversations()}
    mc = [r for r in rows if r["family"] == "multichat"]
    assert len(mc) == 48 and len(rows) == 6 * 48
    for r in mc:
        assert len(r["parts"]) == 1
        msgs = [M(m["role"], m["content"]) for m in convs[r["parts"][0]]["messages"]]
        assert r["text"] == chat.unit_text(fmt, msgs).strip()           # the whole chat in the build's own format
        assert r["n_tokens"] >= 32768 and r["source"] == "wildchat-4.8m"
    assert [r["n_tokens"] for r in mc] == sorted((r["n_tokens"] for r in mc), reverse=True)   # longest first
    rec = man["provenance"]["multichat_build"]
    assert rec["dropped_special"] == ["wildchat:7"] and rec["format"] == name
    assert "wildchat:7" not in {r["parts"][0] for r in mc}
    for f in V2.families:   # the five v2 families: the same docs as the v2 build of the same format
        a = [(r["text"], r["parts"]) for r in rows if r["family"] == f]
        b = [(r["text"], r["parts"]) for r in rows2 if r["family"] == f]
        assert a == b, f


def test_stage1_exclusion_reads_the_multichat_parts(hot: Path) -> None:
    from kvt.data.selfstudy_build import pool_exclusion

    P.build("pool-v3", ToyTok(), {"model": "toy", "id": "toy@0", "fingerprint": "0"}, V3,
            fmt=chat.chat_format("qwen3", {}))
    ex = pool_exclusion("pool-v3")
    _m, _s, rows = read_pin("pool-v3")
    mc = {r["parts"][0] for r in rows if r["family"] == "multichat"}
    assert mc <= ex["uids"] and mc <= ex["group_set"]


def test_multi_turn_guard_tells_qwen3_5_and_qwen3_8_apart() -> None:
    q35, q38 = chat.chat_format("qwen3_5", {}), chat.chat_format("qwen3_8", {"reasoning_effort": "xhigh"})
    assert same_chat_units(q35, q38) and not same_chat_conversations(q35, q38)
    assert same_chat_conversations(q35, q35)
