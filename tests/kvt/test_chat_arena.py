"""tools/chat_arena.py + the chat_arena bench: CSV / loop-JSON tables from synthetic kvt.reason result files.

CPU only, no models, no datasets."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import chat_arena as CA  # noqa: E402
from kvt import reason as R  # noqa: E402
from kvt import reason_benches  # noqa: E402,F401  (registers chat_arena)

MAPS = {"ridge": "rc-r", "KVLingo": "rc-k"}


def _write(path: Path, settings: dict, rows: list[dict], partial_tail: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"settings": settings, "batch": 4})] + [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n" + ('{"id": "q9", "te' if partial_tail else ""))


def _row(i: str, text: str, *, looped: bool = False, finished: bool = True) -> dict:
    return {"id": i, "text": text, "looped": looped, "finished": finished, "gen_tokens": len(text)}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setenv("KVT_REASON_ROOT", str(tmp_path / "reason"))
    root = tmp_path / "reason" / CA.BENCH
    base = {"bench": CA.BENCH, "seed": 0, "max_new": CA.MAX_NEW, "thinking": False}
    ids = ["q1", "q2", "q3", "q4"]
    _write(root / "native" / "8B" / "full-a.jsonl", {**base, "native": "full", "model": "8B"},
           [_row(i, f"8B says {i}<|im_end|>") for i in ids])
    _write(root / "native" / "1.7B" / "full-b.jsonl", {**base, "native": "full", "model": "1.7B"},
           [_row("q1", "small", looped=False), _row("q2", "la la la", looped=True, finished=False)])
    _write(root / "1.7B-to-8B" / "A-_B@rc-r-c.jsonl", {**base, "arm": "A->B@rc-r"},
           [_row(i, "x x x", looped=True, finished=False) for i in ids[:3]] + [_row("q4", "", finished=True)],
           partial_tail=True)
    # a different budget of the same arm must be ignored
    _write(root / "1.7B-to-8B" / "A-_B@rc-k-d.jsonl", {**base, "arm": "A->B@rc-k", "max_new": 4096},
           [_row(i, "wrong budget") for i in ids])
    items = [SimpleNamespace(id=i, context=f"prompt {i},\nwith a comma") for i in ids]
    return items, tmp_path / "out"


def test_csv_and_loop_json(results):
    items, out = results
    c, j, s = CA.build_outputs(items, "1.7B-8B", MAPS, out)
    with c.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["id", "prompt", "prompt_chars", "prompt_tokens", "1.7B", "8B", "ridge", "KVLingo",
                             "1.7B_loop", "8B_loop", "ridge_loop", "KVLingo_loop"]
    assert [r["id"] for r in rows] == ["q1", "q2", "q3", "q4"]
    assert rows[0]["prompt"] == "prompt q1,\nwith a comma" and rows[0]["prompt_chars"] == str(len("prompt q1,\nwith a comma"))
    assert rows[0]["8B"] == "8B says q1"  # stop token stripped
    assert [r["ridge_loop"] for r in rows] == ["1", "1", "1", "0"]
    assert [r["1.7B_loop"] for r in rows] == ["0", "1", "", ""]  # not generated yet -> empty
    assert all(r["KVLingo"] == "" and r["KVLingo_loop"] == "" for r in rows)  # 4096-token file not used

    arms = json.loads(j.read_text())["arms"]
    assert arms["ridge"]["loop_rate"] == pytest.approx(0.75) and arms["ridge"]["n_done"] == 4
    assert arms["ridge"]["empty"] == 1 and arms["ridge"]["cfg"] == "rc-r"
    assert arms["8B"]["loop_rate"] == 0.0 and arms["1.7B"]["loops"] == 1
    assert arms["KVLingo"]["n_done"] == 0 and arms["KVLingo"]["loop_rate"] is None
    d = s["paired_loop_rate_diff"]["ridge"]["minus_8B"]
    assert d["est"] == pytest.approx(0.75) and d["n"] == 4
    assert s["paired_loop_rate_diff"]["ridge"]["minus_1.7B"]["n"] == 2
    assert s["paired_loop_rate_diff"]["KVLingo"]["minus_8B"] is None


def test_chat_arena_bench_format():
    bench = R.REASON_BENCHES["chat_arena"]
    assert not bench.thinking and bench.max_new == CA.MAX_NEW
    assert bench.extract("  hi\n") == "hi" and bench.extract(" \n") is None
    assert bench.check("hi", None) and not bench.check(None, None)

    class CharTok:  # one token per character
        def encode(self, s, add_special_tokens=False):
            return [ord(ch) for ch in s]

    item = R.ReasonItem(id="x", context="  What is 2+2?  ", question="", answer=None)
    ids, split = R.build_ids(CharTok(), item, thinking=False)
    text = "".join(map(chr, ids))
    assert text[:split] == R.HEAD + "  What is 2+2?  "  # A prefills the whole user turn, verbatim
    assert text[split:] == R.TAIL + R.NO_THINK  # B only runs end of turn + header + empty think block
