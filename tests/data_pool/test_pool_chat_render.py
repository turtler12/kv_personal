"""Stage-1 chat units in the receiver's chat format (lily-merge 2026-10-23, decision 6a): ``chat_render = "receiver"``
of ``configs/pools/generic-mix-v2.toml`` (kvt/data/pool.py ``render_chat_units``, kvt/data/chatunits.py).

* toy units (CPU, no real data): a Qwen3 build of the v2 rule is byte-equal to the v1 rule's build; another format's
  build renders every chat unit with that format's turns (and only the chat units change); a unit whose message text
  holds a special token is dropped and counted; ``[builds]`` tables ``{model, units}`` name a build's own units pin.
* real data (``KVT_TEST_REAL_HOT`` = a hot root holding ``data/generic-mix-units-v1`` and ``data/generic-mix-v1``, e.g.
  the pod's /root/kvt; skipped otherwise): all 583 chat units parse and round-trip losslessly, and the v2 rule built
  with Qwen3-1.7B reproduces ``generic-mix-v1`` byte for byte (needs the tokenizer files in the local HF cache).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from kvt import paths
from kvt.data import pool as P
from kvt.data.chatunits import parse_stored, stored_format
from kvt.data.sources import read_pin
from kvt.models import chat
from kvt.models.chat import Message as M

V1, V2 = P.load_rule("generic-mix-v1"), P.load_rule("generic-mix-v2")
REAL = os.environ.get("KVT_TEST_REAL_HOT")


def qwen_unit(i: int, pad: int = 0) -> str:
    return (f"<|im_start|>user\nQuestion {i}: what is {i} + {i}?<|im_end|>\n<|im_start|>assistant\n<think>\n"
            f"Add {i} and {i}.\n</think>\n\nThe answer is {2 * i}.{' ok' * pad}<|im_end|>")


class ToyTok:
    """``encode`` = whitespace words; ``<|im_start|>`` inside a word is the special id 7."""

    all_special_ids = (7,)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [7 if "<|im_start|>" in w else 0 for w in text.split()]

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["<|im_start|>" for _ in ids]


def write_units(hot: Path, rows: list[dict[str, object]], pin: str = "generic-mix-units-v1") -> None:
    from kvt.store.atomic import sha256_bytes

    base = hot / paths.data_rel(pin)
    base.mkdir(parents=True)
    payload = P.encode_rows(rows)
    (base / "units.jsonl").write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": pin, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "test", "provenance": {"test": True}}))


def toy_rows(bad: int | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for key, fam in (("code", "code"), ("dialogue", "dialogue"), ("web", "web"), ("openthoughts", "puzzle"),
                     ("kk", "puzzle"), ("fld", "puzzle")):
        n = 48 * 9 if fam != "puzzle" else 17 * 9
        rows += [{"key": key, "family": fam, "source": key, "uid": f"{key}:{i}", "text": " ".join(["t"] * 4000)}
                 for i in range(n)]
    for i in range(48 * 40):
        text = qwen_unit(i, pad=1000)
        if i == bad:
            text = text.replace("Question", "Question <|im_start|>", 1)
        rows.append({"key": "chat", "family": "chat", "source": "am-qwen3", "uid": f"am:x:{i}", "text": text})
    return rows


@pytest.fixture
def hot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "hot"
    monkeypatch.setenv("KVT_HOT", str(h))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return h


def test_rules() -> None:
    assert V1.chat_render is None and V2.chat_render == "receiver"
    assert "chat_render" not in V1.provenance() and V2.provenance()["chat_render"] == P.CHAT_RENDER_RULE
    assert {k: getattr(V1, k) for k in ("units", "families", "sources", "docs_per_family", "doc_tokens", "joiner",
                                        "max_chars", "selection")} \
        == {k: getattr(V2, k) for k in ("units", "families", "sources", "docs_per_family", "doc_tokens", "joiner",
                                        "max_chars", "selection")}   # one knob: chat_render
    assert dict(V2.builds) == {"generic-mix-v2-mistral-128b": "mistral-128b", "generic-mix-v2-glm5.3": "glm5.3",
                               "generic-mix-v2-qwen3.5": "qwen3.5-4b", "generic-mix-v2-gemma4": "gemma-4-31b"}
    assert all(V2.units_for(p) == V2.units for p in V2.builds)


def test_qwen3_build_equals_v1_and_other_formats_render_their_turns(hot: Path) -> None:
    write_units(hot, toy_rows())
    tokinfo = {"model": "toy", "id": "toy@0", "fingerprint": "0"}
    a = P.build("pool-v1", ToyTok(), tokinfo, V1)
    b = P.build("pool-v2-qwen3", ToyTok(), tokinfo, V2, fmt=chat.chat_format("qwen3", {}))
    assert a["sha256"] == b["sha256"]
    with pytest.raises(ValueError, match="pass fmt"):
        P.build("pool-v2-nofmt", ToyTok(), tokinfo, V2)
    m = P.build("pool-v2-mistral", ToyTok(), tokinfo, V2, fmt=chat.chat_format("mistral3", {}))
    _man, _sha, rows_a = read_pin("pool-v1")
    man, _sha, rows_m = read_pin("pool-v2-mistral")
    assert man["provenance"]["chat_render_build"] == {"format": "mistral3", "options": {}, "units": 48 * 40,
                                                      "dropped_special": []}
    for ra, rm in zip(rows_a, rows_m, strict=True):
        if ra["family"] != "chat":
            assert ra == rm
            continue
        assert "<|im_start|>" not in rm["text"] and "[INST]Question" in rm["text"]
        assert rm["text"].startswith('[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "none"}'
                                     '[/MODEL_SETTINGS][INST]Question')
        assert "[/INST][THINK]Add" in rm["text"] and "</s>\n\n[SYSTEM_PROMPT]" in rm["text"]
    assert m["sha256"] != a["sha256"]


def test_a_unit_with_special_text_is_dropped(hot: Path) -> None:
    write_units(hot, toy_rows(bad=3))
    P.build("pool-v2-glm", ToyTok(), {"model": "toy", "id": "toy@0", "fingerprint": "0"}, V2,
            fmt=chat.chat_format("glm5", {"effort": "high"}))
    man, _sha, rows = read_pin("pool-v2-glm")
    assert man["provenance"]["chat_render_build"]["dropped_special"] == ["am:x:3"]
    parts = [p for r in rows for p in r["parts"]]
    assert "am:x:3" not in parts and "am:x:4" in parts


def test_builds_table_names_a_units_pin(tmp_path: Path) -> None:
    root = tmp_path / "configs"
    (root / "pools").mkdir(parents=True)
    shutil.copy(paths.configs_dir() / "globals.toml", root / "globals.toml")
    text = (paths.configs_dir() / "pools" / "generic-mix-v2.toml").read_text()
    old = '"generic-mix-v2-glm5.3" = { model = "glm5.3", chat_options = { effort = "high" } }'
    assert old in text
    text = text.replace(old, '"generic-mix-v2-glm5.3" = { model = "glm5.3", units = "units-glm", '
                             'chat_options = { effort = "high" } }')
    (root / "pools" / "x.toml").write_text(text)
    r = P.load_rule("x", root=root)
    assert r.builds["generic-mix-v2-glm5.3"] == "glm5.3" and r.units_for("generic-mix-v2-glm5.3") == "units-glm"
    assert r.units_for("generic-mix-v2-qwen3.5") == "generic-mix-units-v1"
    assert r.chat_options_for("generic-mix-v2-glm5.3") == {"effort": "high"} and r.chat_options_for(
        "generic-mix-v2-qwen3.5") == {}
    (root / "pools" / "x.toml").write_text(text.replace('units = "units-glm"', 'unit = "units-glm"'))
    with pytest.raises(ValueError, match="model name or"):
        P.load_rule("x", root=root)
    (root / "pools" / "x.toml").write_text(text.replace('chat_render = "receiver"', 'chat_render = "qwen"'))
    with pytest.raises(ValueError, match="chat_render"):
        P.load_rule("x", root=root)


def test_qwen3_5_and_qwen3_8_render_one_exchange_alike() -> None:
    msgs = parse_stored("generic-mix-units-v1", qwen_unit(5))
    assert chat.unit_text(chat.chat_format("qwen3_5", {}), msgs) \
        == chat.unit_text(chat.chat_format("qwen3_8", {"reasoning_effort": "xhigh"}), msgs)
    assert msgs == (M("user", "Question 5: what is 5 + 5?"), M("assistant", "The answer is 10.", reasoning="Add 5 and 5."))
    assert stored_format("generic-mix-units-v1").name == stored_format("generic-selfstudy-chat-units-v1").name == "qwen3"
    with pytest.raises(KeyError, match="chat_units"):
        stored_format("no-such-units")
    for name, opts in (("mistral3", {}), ("glm5", {"effort": "high"}), ("qwen3_5", {})):   # any format parses its own
        f = chat.chat_format(name, opts)
        assert chat.parse_unit(f, chat.unit_text(f, msgs)) == msgs
    with pytest.raises(ValueError, match="one qwen3 exchange"):
        parse_stored("generic-mix-units-v1", qwen_unit(5) + "\n")
    with pytest.raises(ValueError, match="round-trip"):     # Qwen3 strips the reasoning's newlines: not lossless
        parse_stored("generic-mix-units-v1", qwen_unit(5).replace("<think>\nAdd", "<think>\n\nAdd"))


# ------------------------------------------------------------------------------------------------- real data
@pytest.mark.skipif(REAL is None, reason="KVT_TEST_REAL_HOT (a hot root with the real pins) not set")
def test_real_units_round_trip_and_v2_qwen3_build_is_v1(hot: Path) -> None:
    from huggingface_hub import constants

    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    real = Path(str(REAL))
    (hot / "data").mkdir(parents=True)
    for pin in ("generic-mix-units-v1", "generic-mix-v1"):
        (hot / "data" / pin).symlink_to(real / "data" / pin)
    _sha, units = P.read_units("generic-mix-units-v1")
    assert len(units["chat"]) == 583
    for u in units["chat"]:
        parse_stored("generic-mix-units-v1", u.text)                     # lossless (asserted inside)
    spec = load_model("qwen3-1.7b")
    try:
        tok = load_tokenizer(spec, cache_dir=constants.HF_HUB_CACHE, local_files_only=True)
    except OSError:
        pytest.skip("qwen3-1.7b tokenizer files not in the local HF cache")
    out = P.build("generic-mix-v2-qwen3-check", tok, {"model": spec.name, "id": "x", "fingerprint":
                                                      tokenizer_fingerprint(tok)}, V2, fmt=chat.for_spec(spec))
    v1_man = json.loads((hot / "data" / "generic-mix-v1" / "MANIFEST.json").read_text())
    assert out["sha256"] == next(f["sha256"] for f in v1_man["files"] if f["path"] == "generic-mix-v1.jsonl")
