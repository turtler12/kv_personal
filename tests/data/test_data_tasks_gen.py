"""kvt/data/tasks_gen.py + the ``tasks`` family of kvt/data/selfstudy_build.py with a TOY tokenizer (word / space /
punctuation tokens; no HF files needed). The real build (Qwen3-8B tokenizer, the long units + chat units pins, the
eval-longctx pin for the MRCR / eval-prompt n-gram checks) runs on the pod:
``python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 9216 --answers-cap 1024 --add-family tasks``.

* Generators on a toy repo / meeting / web page / chat transcript: deterministic per seed, every gold re-derived from
  the context by :func:`kvt.data.tasks_gen.verify` (a corrupted gold is caught), absent quotes absent, no banned
  phrase, positions follow u_pos.
* Phrasings: no banned phrase, no word 8-gram shared with any configs/evals prompt string.
* Schedule: the judge's 590 / 45 split exactly (rows per subtype x source, held-out shares, kinds, absent rows).
* build_added(tasks) on fixture pins: v1 rows byte-identical and in order, held-out = v1's 100 + the first tasks
  rows, carry rows byte-identical to the copy pin, units never reused / never excluded ones, every whole prompt <= its
  target <= L - A, deterministic sha, TOML + pin load, prompt tokens match the receiver's chat format.
* pin_chat_units: side split, the self-study prefixes checked against the units pin.
* Chat rows (lily-merge decision 6b): the row stores REAL turns (``messages``, empty context: the receiver renders
  them in its own chat format, the question a new user turn); golds are generated / verified on the plain
  role-labelled transcript (sidecar ``plain``) whose messages equal the stored turns, and no quotable unit carries a
  role label; the build refuses any row whose texts encode to special / added tokens of the receiver tokenizer
  (:func:`special_token_rows`).
"""

from __future__ import annotations

import json
import random
import re
import tomllib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.data import tasks_gen as TG
from kvt.models.chat import FORMATS

QWEN3 = FORMATS["qwen3"]   # the toy units below are stored in the Qwen3 format (as generic-selfstudy-chat-units-v1)


class ToyTok:
    """Reversible toy tokenizer: tokens = runs of word characters, single whitespace, single other characters."""

    all_special_ids: tuple[int, ...] = ()
    unk_token_id = None

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.inv: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out = []
        for t in re.findall(r"\w+|\s|[^\w\s]", text):
            if t not in self.vocab:
                self.vocab[t] = len(self.inv)
                self.inv.append(t)
            out.append(self.vocab[t])
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self.inv[i] for i in ids)


TOK = ToyTok()


def count(text: str) -> int:
    return len(TOK.encode(text))


# ------------------------------------------------------------------------------------------------- toy documents
_SYL = ("ka", "lo", "mer", "vin", "tas", "rel", "dor", "pha", "sil", "quen", "bra", "nor", "tez", "wil", "yan", "gor")


def _vocab(rng: random.Random, n: int) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        w = "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3)))
        if w not in out and len(w) >= 5:
            out.append(w)
    return out


def _sentence(rng: random.Random, vocab: list[str], year: bool = False) -> str:
    n = rng.randint(6, 18)
    ws = [vocab[min(len(vocab) - 1, int(rng.paretovariate(0.6)) - 1)] if rng.random() < 0.5 else rng.choice(vocab)
          for _ in range(n)]
    if year:
        ws.insert(rng.randrange(len(ws)), str(rng.randint(1700, 2030)))
    return ws[0].capitalize() + " " + " ".join(ws[1:]) + "."


def web_doc(seed: int, n_par: int = 120) -> str:
    rng = random.Random(seed)
    vocab = _vocab(rng, 1500)
    pars = []
    for _i in range(n_par):
        pars.append(" ".join(_sentence(rng, vocab, year=rng.random() < 0.025) for _ in range(rng.randint(1, 6))))
    return "\n".join(pars)


def meeting(seed: int, n_seg: int = 12) -> list[dict[str, str]]:
    rng = random.Random(seed)
    vocab = _vocab(rng, 1200)
    segs = []
    for s in range(n_seg):
        lines = []
        for _ in range(rng.randint(6, 14)):
            spk = f"Speaker {rng.choice((0, 0, 1, 2, 3, 4))}"
            lines.append(f"{spk}: " + " ".join(_sentence(rng, vocab) for _ in range(rng.randint(1, 5))))
        segs.append({"text": "\n".join(lines), "reference": f"Item {s} of meeting {seed}."})
    return segs


def repo_files(seed: int, n_files: int = 8) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    vocab = _vocab(rng, 300)
    names = [f"{a}_{b}" for a, b in zip(vocab[:60], vocab[60:120], strict=True)]
    files = []
    defined: list[str] = []
    for f in range(n_files):
        path = f"pkg/mod_{vocab[200 + f]}.py"
        body = [f"import os.path as osp_{f}", f"from collections import OrderedDict as ODict{f}", ""]
        for j in range(rng.randint(3, 7)):
            name = names[(f * 7 + j) % len(names)] + f"_{f}{j}"
            body.append("@staticmethod" if rng.random() < 0.2 else f"# helper {j} of {path}")
            body.append(f"def {name}(x, y={j}):")
            body.append(f'    """{_sentence(rng, vocab)}"""')
            for _ in range(rng.randint(4, 14)):
                v = rng.choice(vocab[:40])
                if defined and rng.random() < 0.4:
                    body.append(f"    {v} = {rng.choice(defined)}(x, {rng.randint(1, 99)})")
                else:
                    body.append(f"    {v} = osp_{f}.join(str(x), '{rng.choice(vocab)}') + str(y * {rng.randint(2, 9)})")
            body.append(f"    return ODict{f}(value={v})")
            body.append("")
            defined.append(name)
        body.append(f"class {vocab[220 + f].capitalize()}Store:")
        body.append("    def load(self, key):")
        body.append(f"        return {rng.choice(defined)}(key, 3)")
        body.append("")
        files.append((path, "\n".join(body)))
    return files


def chat_conv(seed: int, cat: str) -> str:
    rng = random.Random(seed)
    vocab = _vocab(rng, 800)
    q = " ".join(_sentence(rng, vocab) for _ in range(rng.randint(2, 6)))
    think = " ".join(_sentence(rng, vocab) for _ in range(rng.randint(4, 20)))
    ans = "\n".join(" ".join(_sentence(rng, vocab) for _ in range(rng.randint(2, 5))) for _ in range(rng.randint(3, 9)))
    return (f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n{think}\n</think>\n\n{ans}"
            f"<|im_end|>")


def code_ctx(seed: int) -> str:
    return "\n\n".join(f"# file: owner/repo{seed}/{p}\n{t}" for p, t in repo_files(seed))


def dialogue_ctx(seed: int) -> str:
    return "\n\n".join(s["text"] for s in meeting(seed))


def chat_ctx(seed: int, n: int = 5) -> tuple[str, list[str]]:
    rng = random.Random(seed)
    cats = [rng.choice(("math", "math", "code", "science")) for _ in range(n)]
    plain = [TG.plain_conversation(chat_conv(seed * 100 + i, c), QWEN3) for i, c in enumerate(cats)]
    assert all(p is not None for p in plain)
    return TG.CHAT_SEP.join(plain), cats  # type: ignore[arg-type]


CTX = {"code": code_ctx(1), "dialogue": dialogue_ctx(2), "web": web_doc(3)}


# ------------------------------------------------------------------------------------------------- generators
CASES = [("next", s) for s in ("code", "web", "dialogue", "chat")] + [("span", s) for s in ("code", "web", "dialogue")] \
    + [("kth", s) for s in ("code", "web", "dialogue", "chat")] + [("turn", "dialogue"), ("turn", "chat")] \
    + [("order", s) for s in ("code", "web", "dialogue", "chat")] + [("locate", s) for s in ("code", "web", "dialogue")] \
    + [("xref", "dialogue"), ("chatrecall", "chat")]


@pytest.mark.parametrize(("sub", "src"), CASES)
def test_generators(sub: str, src: str) -> None:
    built = 0
    for seed in range(24):
        if src == "chat":
            ctx, cats = chat_ctx(seed, 6)
            opts = {"categories": cats} if sub == "chatrecall" else {}
        else:
            ctx, opts = CTX[src], {}
        u = (seed + 0.5) / 24
        t = TG.generate(sub, random.Random(seed), ctx, src, u, count, **opts)
        if t is None:
            continue
        built += 1
        assert t == TG.generate(sub, random.Random(seed), ctx, src, u, count, **opts)      # deterministic
        assert TG.verify(ctx, t) == [], (t.question, t.gold)
        assert not TG.banned_in(t.question) and t.subtype == sub and t.source == src
        if t.pos is not None:
            assert 0 <= t.pos < 1
        bad = replace(t, gold=t.gold + " extra")
        assert TG.verify(ctx, bad), "a corrupted gold must be caught"
    assert built >= 12, f"{sub}/{src}: only {built} of 24 seeds gave a task"


def test_positions_follow_u_pos() -> None:
    ctx = CTX["web"]
    for u in (0.05, 0.5, 0.95):
        ps = [TG.generate("next", random.Random(s), ctx, "web", u, count).pos for s in range(10)]
        assert all(p is not None and abs(p - u) < 0.1 for p in ps), (u, ps)


@pytest.mark.parametrize(("sub", "src"), [("next", "code"), ("next", "web"), ("kth", "web"), ("order", "dialogue"),
                                          ("xref", "dialogue")])
def test_absent_variants(sub: str, src: str) -> None:
    ctx = CTX[src]
    n = 0
    for seed in range(12):
        t = TG.generate(sub, random.Random(seed), ctx, src, 0.4, count, absent=True)
        if t is None:
            continue
        n += 1
        assert t.absent and TG.verify(ctx, t) == []
        if sub == "kth":
            assert t.detail["k"] == t.detail["n"] + 1 and "no " in t.gold
        else:
            assert "does not occur" in t.gold
            quoted = t.detail.get("anchor") or t.detail.get("quote") or (
                t.detail["a"] if t.detail["missing"] == "A" else t.detail["b"])
            assert quoted not in ctx
    assert n >= 6


@pytest.mark.parametrize("kind", ["term", "topids", "defs"])
def test_count_code(kind: str) -> None:
    ok = 0
    for seed in range(12):
        t = TG.generate("count", random.Random(seed), CTX["code"], "code", 0.5, count, kind=kind)
        if t is not None:
            ok += 1
            assert TG.verify(CTX["code"], t) == [] and t.detail["kind"] == kind
    assert ok >= 6


@pytest.mark.parametrize(("kind", "src"), [("speakers", "dialogue"), ("term", "dialogue"), ("years", "web"),
                                           ("term", "web")])
def test_count_text(kind: str, src: str) -> None:
    t = TG.generate("count", random.Random(0), CTX[src], src, 0.5, count, kind=kind)
    assert t is not None and TG.verify(CTX[src], t) == []
    if kind == "speakers":
        n = Counter(m[1] for m in re.finditer(r"^(Speaker \d+):", CTX[src], re.M))
        assert t.gold.split("\n")[0] == f"Speaker {CTX[src][8]}: {n['Speaker ' + CTX[src][8]]}"


@pytest.mark.parametrize("kind", ["defof", "callers", "alias"])
def test_xref_code(kind: str) -> None:
    ok = 0
    for seed in range(12):
        t = TG.generate("xref", random.Random(seed), CTX["code"], "code", 0.5, count, kind=kind)
        if t is None:
            continue
        ok += 1
        assert TG.verify(CTX["code"], t) == []
        if kind == "defof":
            path, line = t.gold.split("\n")
            assert line.startswith("def ") and f"# file: {path}" in CTX["code"]
        if kind == "alias":
            assert t.gold.split("\n")[0] in ("os.path", "collections.OrderedDict")
    assert ok >= 6


def test_code_span_and_locate() -> None:
    ci = TG.code_info(CTX["code"])
    blocks = TG._code_blocks(CTX["code"], ci)
    assert blocks and all(b[2].lstrip().startswith(("def ", "@", "class ")) for b in blocks)
    u = next(x for x in TG.code_lines(CTX["code"]) if x.text.startswith("return ODict"))
    assert TG._locate_gold(CTX["code"], "code", u, ci).split(": ")[1] not in ("module level", None)


def test_chat_parsing() -> None:
    ctx, cats = chat_ctx(7, 4)
    ms = TG.messages(ctx)
    assert [m[0] for m in ms] == ["user", "assistant"] * 4
    assert all(ctx[o:o + len(c)] == c for _r, c, o in ms)
    assert ctx.startswith("User: ") and not any(m in ctx for m in TG.CHAT_MARKUP)
    assert all(c == c.strip() and c for _r, c, _o in ms)
    src = [chat_conv(700 + i, c) for i, c in enumerate(cats)]
    for (_r, c, _o), s in zip(ms[1::2], src, strict=True):          # the reply = the final answer, reasoning dropped
        assert c == s.split("</think>", 1)[1].removesuffix("<|im_end|>").strip()


def test_chat_units_have_no_role_labels() -> None:
    """The receiver sees real turns, never the transcript's labels: no quotable chat unit starts with one, and a
    message's first sentence is its content's (lily-merge decision 6b)."""
    ctx, _cats = chat_ctx(3, 4)
    us = TG.units_of(ctx, "chat")
    assert us and not any(u.text.startswith(("User:", "Assistant:")) for u in us)
    assert all(ctx[u.off:u.off + len(u.text)] == u.text for u in us)
    firsts = {c[: 20] for _r, c, _o in TG.messages(ctx)}
    assert firsts <= {u.text[:20] for u in us}
    assert any(u.text.startswith("User: ") for u in TG.sentences(ctx))     # the labels the chat units leave out


def test_plain_conversation() -> None:
    conv = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\nadd them\n</think>\n\n4<|im_end|>"
    assert TG.plain_conversation(conv, QWEN3) == "User: What is 2 + 2?\n\nAssistant: 4"
    assert TG.messages("User: a\nb\n\nc\n\nAssistant: d") == [("user", "a\nb\n\nc", 6), ("assistant", "d", 25)]
    bad = [conv.replace("2 + 2?", "2 + 2?\nAssistant: 5"),                      # a label line: ambiguous parse
           conv.replace("2 + 2?", "<|endoftext|>"), conv.replace("2 + 2?", "[INST] hi [/INST]"),
           conv.replace("\n4", "\n<think>4"), conv.replace("</think>", ""),     # think left / unclosed
           conv.replace("<|im_start|>user", "<|im_start|>system"), conv.replace("What is 2 + 2?", " "),
           conv + "\ntrailing"]
    assert all(TG.plain_conversation(b, QWEN3) is None for b in bad)


def test_special_token_guard() -> None:
    from g_data_util import tokenizer

    from kvt.data import selfstudy_build as SB

    tok = tokenizer("qwen3-8b")
    ctx, _cats = chat_ctx(3, 4)
    marked = "\n".join(chat_conv(300 + i, "math") for i in range(2))
    got = SB.special_token_rows(tok, {"plain": ctx + "\n\nRepeat my second message.", "marked": marked,
                                      "think": "a <think> b", "end": "x<|endoftext|>"})
    assert set(got) == {"marked", "think", "end"}
    assert set(got["marked"]) >= set(tok.convert_tokens_to_ids(["<|im_start|>", "<|im_end|>", "<think>"]))


def test_phrasings_clean() -> None:
    for g in TG.PHRASINGS.values():
        for ts in g.values():
            for t in ts:
                assert not TG.banned_in(t), t
    texts: list[str] = []

    def walk(x: object) -> None:
        if isinstance(x, str):
            texts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    root = Path(__file__).resolve().parents[2] / "configs" / "evals"
    for f in sorted(root.glob("*.toml")):
        walk(tomllib.loads(f.read_text()))
    ev: set[tuple[str, ...]] = set()
    for t in texts:
        w = re.findall(r"[a-z0-9']+", t.lower())
        ev |= {tuple(w[i:i + 8]) for i in range(len(w) - 7)}
    assert len(texts) > 20 and not TG.phrasing_ngrams(8) & ev


# ------------------------------------------------------------------------------------------------- schedule
def test_schedule_590() -> None:
    from kvt.data import selfstudy_build as SB

    s = SB.tasks_schedule(590, 45)
    assert len(s) == 590 and [x["k"] for x in s] == list(range(590))
    by = Counter((x["subtype"], x["source"]) for x in s)
    assert by == Counter({(st, src): n for st, d in SB.TASKS_SHARES.items() for src, n in d.items()})
    held = Counter(x["subtype"] for x in s[:45])
    assert held == {"next": 5, "span": 4, "kth": 7, "turn": 5, "order": 5, "count": 5, "xref": 5, "locate": 4,
                    "chatrecall": 2, "carry": 3}
    assert all(x["heldout"] for x in s[:45]) and not any(x["heldout"] for x in s[45:])
    kinds = Counter((x["subtype"], x["source"], x["kind"]) for x in s if x["kind"])
    assert kinds[("xref", "code", "defof")] == kinds[("xref", "code", "callers")] == 15
    assert kinds[("xref", "code", "alias")] == 10
    q = [x for x in s if x["subtype"] in ("next", "kth", "order") or (x["subtype"] == "xref" and x["source"] == "dialogue")]
    assert sum(x["absent"] for x in q) == 25 and len(q) == 250
    assert s == SB.tasks_schedule(590, 45)


def test_gates() -> None:
    from kvt.data import selfstudy_build as SB

    def rec(sub: str, pos: float | None, **kw: object) -> dict:
        return {"subtype": sub, "source": "web", "kind": None, "heldout": False, "prompt_tokens": 100,
                "context_tokens": 90, "gold_tokens": 5, "pos": pos, "absent": False, "lookalike_after": True,
                "detail": {}, **kw}

    side = [rec("next", (i + 0.5) / 200) for i in range(200)] + [rec("kth", 0.5, absent=True)] * 22
    _c, fail = SB.tasks_counts(side)
    assert len(fail) == 1 and "deciles" in fail[0]          # 22 extra rows at .5 break the decile gate
    side = [rec("next", (i + 0.5) / 200, absent=i % 10 == 0) for i in range(200)]
    c, fail = SB.tasks_counts(side)
    assert fail == [] or all("deciles" in f for f in fail)
    assert c["absent_share"] == 0.1


# ------------------------------------------------------------------------------------------------- the build
def _fixture_pins(roots: Path) -> list[dict]:
    from g_data_util import write_pin
    from test_data_copy_gen import _fixture_pins as copy_fixture

    from kvt.data import selfstudy_build as SB

    base = copy_fixture(roots)        # v1 (105 rows), long units (web only), L32k / retr / pool pins
    long = [json.loads(x) for x in (roots / f"data/{SB.LONG_UNITS_PIN}/units.jsonl").read_bytes().split(b"\n") if x]
    for i in range(30):
        side = ("stream", "selfstudy")[i % 9 == 8]
        for p, t in repo_files(1000 + i):
            long.append({"key": "code", "family": "code", "source": "github-code-clean", "uid": f"code:o/r{i}/{p}",
                         "group": f"o/r{i}", "side": side, "path": p, "license": "mit", "shard": 4,
                         "text": f"# file: o/r{i}/{p}\n{t}"})
        long.append({"key": "dialogue", "family": "dialogue", "source": "meetingbank", "uid": f"meetingbank:M{i}",
                     "group": f"meetingbank:M{i}", "side": side, "segments": meeting(2000 + i, 40)})
        long.append({"key": "web", "family": "web", "source": "fineweb", "uid": f"fineweb:w{i}",
                     "group": f"fineweb:w{i}", "side": side, "text": web_doc(3000 + i, 400)})
    write_pin(roots, SB.LONG_UNITS_PIN, long, provenance={"fixture": True}, file="units.jsonl")
    pool = [{"id": "d", "parts": [f"code:o/r3/{repo_files(1003)[1][0]}", "meetingbank:M4", "fineweb:w5"]}]
    write_pin(roots, "generic-mix-v1", pool, provenance={"f": 1})    # excludes repo o/r3, meeting M4, page w5
    rng = random.Random(5)
    chats = [{"key": "chat", "family": "chat", "source": "am-qwen3", "uid": f"am:{c}:{i}", "group": f"am:{c}:{i}",
              "side": ("selfstudy", "stream")[i % 3 > 0], "category": c, "text": chat_conv(4000 + i, c)}
             for i, c in enumerate(rng.choice(("math", "math", "code", "science")) for _ in range(400))]
    write_pin(roots, SB.CHAT_UNITS_PIN, chats, provenance={"fixture": True}, file="units.jsonl")
    return base


def test_tasks_build(roots: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.config.load import load_model
    from kvt.data import selfstudy_build as SB
    from kvt.data.prompts import load_prompt_set, split_rows
    from kvt.models.chat import conversation_ids, for_spec, tail_ids, user_ids

    spec = load_model("qwen3-8b")
    monkeypatch.setattr(SB, "_tokenizer", lambda model, cache_dir: (spec, TOK, "fp"))
    base = _fixture_pins(roots)
    cfg_root = tmp_path / "configs"
    (cfg_root / "prompts").mkdir(parents=True)
    L, A = 9216, 1024
    SB.build_added("qwen3-8b", L, A, SB.TASKS_CARRY_PIN, add_family="copy", n_add=20, n_heldout_add=5,
                   log=lambda _m: None)
    copy_rows = {json.loads(x)["id"]: json.loads(x)
                 for x in (roots / f"data/{SB.TASKS_CARRY_PIN}/contexts.jsonl").read_bytes().split(b"\n") if x}
    n_add, n_held = 60, 10
    kw = {"n_add": n_add, "n_heldout_add": n_held, "salt": "t", "log": lambda _m: None, "check_evals": False,
          "gates": False}
    out1 = SB._build_added_tasks("qwen3-8b", L, A, "tasks-fixture",
                                 config_out=cfg_root / "prompts" / "tasks-fixture.toml", **kw)
    assert SB._build_added_tasks("qwen3-8b", L, A, "tasks-fixture", **kw)["sha256"] == out1["sha256"]
    rows = [json.loads(x) for x in (roots / "data/tasks-fixture/contexts.jsonl").read_bytes().split(b"\n") if x]
    assert len(rows) == len(base) + n_add and out1["heldout"] == 100 + n_held
    assert [r for r in rows if r["family"] != "tasks"] == base                         # v1 verbatim, in order
    assert sum(r["family"] == "tasks" for r in rows[:100 + n_held]) == n_held
    side = json.loads((roots / "data/tasks-fixture/tasks_facts.json").read_text())
    sched = SB.tasks_schedule(n_add, n_held)
    assert [(s["subtype"], s["source"]) for s in side] == [(x["subtype"], x["source"]) for x in sched]
    by_id = {r["id"]: r for r in rows}
    units = [u for s in side for u in s["units"]]
    assert len(units) == len(set(units))                                                # a unit at most once
    assert not {"code:o/r3", "meetingbank:M4", "fineweb:w5"} & set(units)               # pool parts excluded
    assert not {u for u in units if u.startswith("fineweb:")} & {"fineweb:0", "fineweb:1", "fineweb:2"}
    for s in side:
        r = by_id[s["id"]]
        assert r["fill"] == {"question": s["question"]} and s["prompt_tokens"] <= L - A
        if s["source"] == "chat":            # real turns; the plain transcript only in the sidecar
            assert r["context"] == "" and r["messages"][0]["role"] == "user" and "plain" in s
            assert TG.chat_messages(s["plain"]) == [{"role": m["role"], "content": m["content"]}
                                                    for m in r["messages"]]
            assert all(m["reasoning"] for m in r["messages"] if m["role"] == "assistant")
            assert not any(x in t for m in r["messages"] for t in m.values() for x in TG.CHAT_MARKUP)
            for g in (s["gold"], *s["detail"].get("items", ())):
                assert not g.startswith(("User: ", "Assistant: ")) and "\nUser: " not in g, s["id"]
        if s["subtype"] == "carry":
            c = copy_rows[s["copy_id"]]
            assert (r["context"], r["fill"]) == (c["context"], c["fill"]) and s["kind"] in ("table", "log")
            continue
        assert s["prompt_tokens"] <= s["target_tokens"]
        t = TG.Task(s["subtype"], s["source"], s["question"], s["gold"], s["detail"], s["pos"], s["absent"])
        assert TG.verify(s.get("plain", r["context"]), t) == [], s["id"]
        assert not TG.banned_in(s["question"])
    assert all(by_id[s["id"]]["id"].startswith(f"tasks:{s['subtype']}:") for s in side)
    pset = load_prompt_set("tasks-fixture", root=cfg_root)
    fmt = for_spec(spec)
    sp = {s["id"]: s for s in side}
    n_chat = 0
    for r in pset.rows:
        if r.family == "tasks":
            assert r.thinking is False and r.instruction == sp[r.id]["question"]
            if r.history:
                n_chat += 1
                n = len(conversation_ids(fmt, TOK, r.history, r.instruction, thinking=False)[0])
            else:
                n = len(user_ids(fmt, TOK, r.context + r.instruction, thinking=False)) + len(tail_ids(fmt, TOK, False))
            assert n == sp[r.id]["prompt_tokens"]
    assert n_chat == sum(s["source"] == "chat" for s in side) > 0
    train, held = split_rows(pset, n_train=len(rows) - 100 - n_held, n_heldout=100 + n_held)
    assert sum(r.family == "tasks" for r in held) == n_held
    assert sum(r.family == "tasks" for r in train) == n_add - n_held
    held_units = {u for s in side if s["heldout"] for u in s["units"]}
    assert not held_units & {u for s in side if not s["heldout"] for u in s["units"]}


class SpecialToyTok(ToyTok):
    """ToyTok with Qwen3's chat markers as single special tokens (ids 10**6 + i)."""

    MARKS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
    all_special_ids = tuple(10**6 + i for i in range(len(MARKS)))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for part in re.split("(" + "|".join(re.escape(m) for m in self.MARKS) + ")", text):
            out += [10**6 + self.MARKS.index(part)] if part in self.MARKS else super().encode(part)
        return out


def test_tasks_build_refuses_markup(roots: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A row whose text holds chat markup (here: the old open user turn appended to a generated context) makes the
    build refuse: zero special tokens per row is enforced by the builder itself."""
    from kvt.config.load import load_model
    from kvt.data import selfstudy_build as SB

    spec = load_model("qwen3-8b")
    monkeypatch.setattr(SB, "_tokenizer", lambda model, cache_dir: (spec, SpecialToyTok(), "fp"))
    _fixture_pins(roots)
    SB.build_added("qwen3-8b", 9216, 1024, SB.TASKS_CARRY_PIN, add_family="copy", n_add=20, n_heldout_add=5,
                   log=lambda _m: None)
    kw = {"n_add": 60, "n_heldout_add": 10, "salt": "t", "log": lambda _m: None, "check_evals": False,
          "gates": False}
    SB._build_added_tasks("qwen3-8b", 9216, 1024, "tasks-ok", **kw)              # plain chat: builds
    orig = SB.tasks_rows

    def marked(*a: object, **k: object) -> tuple:
        rows, side, info = orig(*a, **k)
        i = next(i for i, r in enumerate(rows) if ":carry:" not in r["id"])
        rows[i] = {**rows[i], "context": rows[i]["context"] + "\n<|im_start|>user"}
        return rows, side, info

    monkeypatch.setattr(SB, "tasks_rows", marked)
    with pytest.raises(AssertionError, match="special / added tokens"):
        SB._build_added_tasks("qwen3-8b", 9216, 1024, "tasks-bad", **kw)


def test_pin_chat_units(roots: Path, tmp_path: Path) -> None:
    import hashlib

    from g_data_util import write_pin

    from kvt.data import selfstudy_build as SB

    def side(uid: str) -> int:
        return int(hashlib.sha256(("generic-v1\0side\0" + uid).encode()).hexdigest()[:8], 16) % 10

    raw, units = [], []
    for i in range(60):
        cat = ("math", "code", "science")[i % 3]
        conv = chat_conv(i, cat)
        head, rest = conv.split("<|im_end|>", 1)
        raw.append({"file": cat, "start": 1000 + i, "category": cat, "id": None, "prefix": head,
                    "response": "<|im_end|>" + rest})
        uid = f"am:{cat}:{1000 + i}"
        if side(uid) == 1:
            units.append({"key": "chat", "family": "chat", "source": "am-qwen3", "uid": uid, "group": uid,
                          "prefix": head})
    write_pin(roots, SB.UNITS_PIN, units, provenance={"f": 1}, file="units.jsonl")
    draw = tmp_path / "draw.jsonl"
    draw.write_text("".join(json.dumps(r) + "\n" for r in raw))
    SB.pin_chat_units(draw)
    got = [json.loads(x) for x in (roots / f"data/{SB.CHAT_UNITS_PIN}/units.jsonl").read_bytes().split(b"\n") if x]
    assert len(got) == sum(side(f"am:{r['category']}:{r['start']}") != 0 for r in raw)
    assert all(g["text"] == chat_conv(int(g["uid"].rsplit(":", 1)[1]) - 1000, g["category"]) for g in got)
    assert {g["side"] for g in got} <= {"selfstudy", "stream"}
    if units:
        units[0]["prefix"] += "x"
        write_pin(roots, SB.UNITS_PIN, units, provenance={"f": 1}, file="units.jsonl")
        with pytest.raises(ValueError, match="differs"):
            SB.pin_chat_units(draw)
