"""CPU tests for the generic data paths (kvt/generic_data.py): the G1 pool's same-source packing (>= the doc length)
and stratified selection keys, unit decontamination (strict ZebraLogic, refined rule), the G2 self-study corpus in
the KVLingo chat path (prompts only, per-row thinking flag in the policy prompt layout), the G2p / G1 / G2 configs,
and unchanged hashes of existing run records."""

import dataclasses
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
DATA = Path(__file__).with_name("data")


class _WordTok:
    def __init__(self):
        self.vocab, self.inv = {}, {}

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
                self.inv[self.vocab[w]] = w
            out.append(self.vocab[w])
        return out

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self.encode(text)}


def _pool_group(prefix, n):
    """n group names whose side is 'pool'."""
    from kvt.generic_data import side_of

    out, i = [], 0
    while len(out) < n:
        g = f"{prefix}{i}"
        if side_of(g) == "pool":
            out.append(g)
        i += 1
    return out


# ---- unchanged hashes of existing records ----

@pytest.mark.parametrize("rec", ("rc_a11b3dc31fd7.json", "rc_3ba4e6d11ff0.json"))
def test_existing_records_rebuild_unchanged(rec):
    from kvt.runconfig import RunConfig

    d = json.loads((DATA / rec).read_text())
    rc = RunConfig.from_dict(d)  # refuses a record whose calib_key / run_hash no longer rebuild
    assert (rc.run_hash(), rc.calib_key(), rc.tag(), rc.slug()) == (d["run_hash"], d["calib_key"], d["store_tag"],
                                                                     d["slug"])
    assert rc.to_dict() == d


def test_legacy_campaign_keys_unchanged():
    from kvt.runconfig import from_learn_args

    rows = [line.split("\t") for line in (DATA / "legacy_fits_1006.tsv").read_text().splitlines()
            if not line.startswith(("#", "legacy_id\t"))]
    for lid, method, calib, flags, key, rh in rows:
        rc = from_learn_args(method, calib, flags.split() if flags else [])
        assert (rc.calib_key(), rc.run_hash()) == (key, rh), lid
    assert len(rows) > 150


# ---- configs ----

def _rc3ba4():
    from kvt.runconfig import RunConfig

    return RunConfig.from_dict(json.loads((DATA / "rc_3ba4e6d11ff0.json").read_text()))


def test_g2p_changes_only_the_stage2_data():
    from kvt.generic_data import G2_COUPLED, selfstudy_stage2
    from kvt.runconfig import RunConfig
    from kvt.sweeps import diff

    base = _rc3ba4()
    g2p = selfstudy_stage2(base)
    assert set(diff(base, g2p)) == G2_COUPLED
    assert (g2p.learned.data, g2p.learned.continuation_source, g2p.learned.min_response) == (
        "reasoning:generic-selfstudy", "policy", 0)
    assert g2p.run_hash() != base.run_hash() and g2p.calib_key() != base.calib_key()  # learned stage -> own tag
    assert "cont4096:policy:natural data:generic-selfstudy loss" in g2p.slug()
    assert RunConfig.from_dict(json.loads(json.dumps(g2p.to_dict()))).run_hash() == g2p.run_hash()
    cfg = g2p.stage_configs()[1]
    assert (cfg.data, cfg.continuation_source, cfg.continuation_mode, cfg.min_response) == (
        "reasoning:generic-selfstudy", "policy", "natural", 0)
    with pytest.raises(ValueError, match="no responses"):  # a prompts-only corpus needs the policy responses
        dataclasses.replace(g2p.learned, continuation_source="next")
    with pytest.raises(ValueError, match="no responses"):
        dataclasses.replace(g2p.learned, min_response=1024)


def test_g1_g2_change_only_declared_knobs(tmp_path, monkeypatch):
    monkeypatch.setenv("KVT_DOMAIN_DIR", str(tmp_path))
    from kvt.generic_data import G1_COUPLED, G2_COUPLED, g_configs
    from kvt.sweeps import diff

    base = _rc3ba4()
    g1, g2 = g_configs(base)
    assert set(diff(base, g1)) == G1_COUPLED and g1.base.corpus == "domain:generic-mix" and g1.base.extra_pool == ""
    assert set(diff(g1, g2)) == G2_COUPLED
    assert g1.learned == base.learned and g1.base.scan_limit == base.base.scan_limit


# ---- G1: packing + stratified keys ----

def test_pack_reaches_target_and_stays_in_one_source():
    from kvt.generic_data import Unit, pack

    tok = _WordTok()
    units = [Unit(f"s:{i}", "web", "fineweb", f"s:{i}", " ".join(f"u{i}w{j}" for j in range(30 + 7 * (i % 4))))
             for i in range(40)]
    ntok = {u.uid: len(tok.encode(u.text)) for u in units}
    docs, nxt = pack(units, ntok, 5, tok, target=100)
    assert len(docs) == 5 and all(d["n_tokens"] >= 100 == 100 for d in docs)
    assert all(len(tok.encode(d["text"])) == d["n_tokens"] >= 100 for d in docs)
    flat = [p for d in docs for p in d["parts"]]
    assert flat == [u.uid for u in units[:nxt]]  # consecutive units, none reused
    for d in docs:  # the doc is exactly its parts joined, and dropping its last part falls below the target
        assert d["text"] == "\n\n".join(units[int(p[2:])].text for p in d["parts"])
        assert sum(ntok[p] for p in d["parts"][:-1]) < 100


def test_pool_docs_same_source_and_puzzle_rotation(monkeypatch):
    import kvt.generic_data as G

    monkeypatch.setattr(G, "DOC_TOKENS", 60)
    tok = _WordTok()
    units, rec = {}, {}
    for key, fam in (("web", "web"), ("code", "code"), ("dialogue", "dialogue"), ("chat", "chat"),
                     ("openthoughts", "puzzle"), ("kk", "puzzle"), ("fld", "puzzle")):
        groups = _pool_group(f"{key}-", 30)
        units[key] = [G.Unit(f"{key}:{g}", fam, key, g, " ".join(f"{g}x{j}" for j in range(25))) for g in groups]
        for u in units[key]:
            rec[u.uid] = {"n_tokens": 25, "drop": None}
    units["kk"] = units["kk"][:3]  # kk runs dry after one doc: the rotation skips it
    rec["web:" + units["web"][0].group]["drop"] = "zebralogic"  # dropped units are never packed
    out = G.pool_docs(units, rec, tok, per_family=6)
    for fam, docs in out.items():
        assert len(docs) == 6 and all(d["n_tokens"] >= 60 for d in docs)
        for d in docs:
            assert {p.split(":")[0] for p in d["parts"]} == {d["source"]}  # same source only
    assert [d["source"] for d in out["puzzle"]] == ["openthoughts", "kk", "fld", "openthoughts", "fld", "openthoughts"]
    assert all(units["web"][0].uid not in d["parts"] for d in out["web"])


def test_stratified_keys_split_train_and_selection_by_family(tmp_path, monkeypatch):
    monkeypatch.setenv("KVT_DOMAIN_DIR", str(tmp_path))
    from kvt import domain
    from kvt.calibration import CalibrationSpec, select_calibration_tokens
    from kvt.generic_data import FAMILIES, grind_id, interleave

    per = {f: [{"family": f, "text": " ".join([f"{f}{j}"] + [f"t{f}{j}w{k}" for k in range(300)])} for j in range(6)]
           for f in FAMILIES}
    rows = interleave(per, 30)
    for slot, d in enumerate(rows):
        d["row"], d["n_tokens"] = slot, 301
        d["id"] = grind_id(f"{d['family']}-{slot}", slot, 30, d["text"], domain.dataset_id("generic-mix"), domain.SPLIT)
    payload = "".join(json.dumps(r) + "\n" for r in rows).encode()
    domain.pool_path("generic-mix").write_bytes(payload)
    domain.meta_path("generic-mix").write_text(json.dumps({"docs": 30, "sha256": hashlib.sha256(payload).hexdigest()}))
    spec = CalibrationSpec(dataset=domain.pin("generic-mix"), train_sequences=20, selection_prompts=5,
                           sequence_length=256, capture_stride=16, scan_limit=160_000)
    tok = _WordTok()
    tr, sel = select_calibration_tokens(spec, tok)
    fam = lambda d: tok.inv[d[0]].rstrip("0123456789")
    assert [fam(d) for d in tr] == [FAMILIES[i % 5] for i in range(20)]  # key order == file order
    assert sorted(fam(d) for d in sel) == sorted(FAMILIES)


# ---- decontamination ----

def test_strict_zebra_and_refined_rule(monkeypatch):
    import kvt.generic_data as G
    from kvt.domain import ngram_hashes

    zebra = "there are five houses in a row and the person who keeps fish lives next to the tea drinker"
    bench = " ".join(f"b{i}" for i in range(400))  # one refined benchmark doc
    monkeypatch.setattr(G, "_TOK", _WordTok())
    G._ZEB.clear(); G._ZEB.update(ngram_hashes(zebra))
    G._REF.clear(); G._REF.update(ngram_hashes(bench))
    clean = "an ordinary text " * 10
    planted = clean + " ".join(zebra.split()[2:15]) + " more words"  # exactly one shared 13-gram
    assert G._scan(("a", clean))[2] is False
    assert G._scan(("b", planted))[2] is True
    copied = clean + " " + " ".join(f"b{i}" for i in range(100, 160))  # a 60-word verbatim passage (> 3%)
    common = " ".join(f"b{i}" for i in range(0, 13))  # one 13-gram that 12 pool units share (boilerplate)
    cands = [("copy", G._scan(("copy", copied))[3])] + [(f"c{i}", G._scan((f"c{i}", f"x{i} " + common))[3])
                                                          for i in range(12)]
    drops = G.refined_drops(cands, {"bench:0": ngram_hashes(bench)})
    assert set(drops) == {"copy"} and drops["copy"]["frac"] >= 0.03


# ---- G2: self-study corpus in the KVLingo chat path ----

def _selfstudy(tmp_path, monkeypatch, rows):
    from kvt import reasoning_corpus as RC

    monkeypatch.setenv("KVT_SELFSTUDY_DIR", str(tmp_path))
    from kvt.generic_data import selfstudy_path

    payload = "".join(json.dumps(r) + "\n" for r in rows).encode()
    selfstudy_path().write_bytes(payload)
    monkeypatch.setitem(RC.CORPORA, "generic-selfstudy", {**RC.CORPORA["generic-selfstudy"],
                                                          "rev": hashlib.sha256(payload).hexdigest()})
    return RC


class _ChatTok:
    """Word tokenizer that maps the chat TAIL / NO_THINK strings to fixed ids."""

    SPECIAL = {"<|im_end|>": 5, "<|endoftext|>": 9}
    eos_token_id = 5
    unk_token_id = None

    def __init__(self):
        self.w = _WordTok()

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def encode(self, text, add_special_tokens=False):
        from kvt.reason import NO_THINK
        from kvt.reasoning_corpus import TAIL

        if text == TAIL:
            return [5, 6, 7]
        if text == TAIL + NO_THINK:
            return [5, 6, 7, 8, 8]
        return [100 + i for i in self.w.encode(text)]


def _rows(n):
    fam = ("code", "dialogue", "web", "puzzle", "chat")
    return [{"id": f"r{i}", "family": fam[i % 5], "category": fam[i % 5], "thinking": fam[i % 5] in ("puzzle", "chat"),
             "prefix": f"<|im_start|>user\n ctx{i} " + "w " * (3 + i), "prefix_tokens": 5 + i, "response": "",
             "response_tokens": 0} for i in range(n)]


def test_selfstudy_docs_and_flags(tmp_path, monkeypatch):
    RC = _selfstudy(tmp_path, monkeypatch, _rows(10))
    tok = _ChatTok()
    tr, he, tc, hc = RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=8, n_heldout=2, cont_len=8,
                                     max_len=48, mode="natural")
    assert len(tr) == 8 and len(he) == 2 and tc == [3] * 8 and hc == [3] * 2
    assert he[0] == tok.encode(_rows(1)[0]["prefix"]) + [5, 6, 7]  # held-out first; placeholder span = TAIL
    flags = RC.row_thinking("reasoning:generic-selfstudy", n_train=8, n_heldout=2)
    assert flags == ([r["thinking"] for r in _rows(10)[2:]], [False, False])
    assert RC.row_thinking("reasoning:am-qwen3", n_train=8, n_heldout=2) is None
    with pytest.raises(ValueError, match="natural"):
        RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=8, n_heldout=2, cont_len=8, max_len=48)
    with pytest.raises(ValueError, match="cap"):  # prompts longer than max_len - cont_len are refused, never skipped
        RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=8, n_heldout=2, cont_len=40, max_len=48,
                        mode="natural")
    monkeypatch.setitem(RC.CORPORA, "generic-selfstudy", {**RC.CORPORA["generic-selfstudy"], "rev": "x"})
    with pytest.raises(ValueError, match="sha256"):
        RC.distill_docs("reasoning:generic-selfstudy", tok, n_train=8, n_heldout=2, cont_len=8, max_len=48,
                        mode="natural")


def test_mixed_thinking_turns_layout_and_sampling():
    from kvt import distill as D
    from kvt.reason import SAMPLING, SAMPLING_NOTHINK

    calls = []

    def fake(model, decode, prefixes, cont_len, *, seed, sampling=None, stop_ids=None, item_keys=None):
        calls.append(([list(p) for p in prefixes], cont_len, sampling, stop_ids, item_keys))
        return [[20 + int(k), 5] for k in item_keys]

    prompts = [[100, 101], [102], [103, 104, 105], [106]]
    with mock.patch.object(D, "policy_continuations", fake):
        tails, turns = D.mixed_thinking_turns(None, "8B", _ChatTok(), prompts, [True, False, True, False], 16)
    (on_p, on_c, on_s, on_stop, on_k), (off_p, off_c, off_s, off_stop, off_k) = calls
    assert on_p == [[100, 101, 5, 6, 7], [103, 104, 105, 5, 6, 7]] and on_c == 16 - 3 and on_s == SAMPLING
    assert off_p == [[102, 5, 6, 7, 8, 8], [106, 5, 6, 7, 8, 8]] and off_c == 16 - 5 and off_s == SAMPLING_NOTHINK
    assert on_k == ["0", "2"] and off_k == ["1", "3"] and on_stop == off_stop == {5, 9}  # row i = stream str(i)
    assert tails == [[5, 6, 7], [5, 6, 7, 8, 8], [5, 6, 7], [5, 6, 7, 8, 8]]
    assert turns == [[20, 5], [21, 5], [22, 5], [23, 5]]


def test_thinking_off_prompt_is_kvt_reason_thinking_off_layout():
    """The OFF row's ids (prompt + tail) are exactly kvt.reason.build_ids(thinking=False) of the same user turn (the
    chat_arena convention: the whole user turn is the context), the ON row's build_ids(thinking=True) -- real
    Qwen3 tokenizer."""
    from kvt import distill as D
    from kvt.reason import ReasonItem, build_ids

    try:
        from kvt.registry import load_tokenizer

        tok = load_tokenizer("8B")
    except Exception as e:  # pragma: no cover - no tokenizer files offline
        pytest.skip(f"Qwen3 tokenizer unavailable: {e}")
    from kvt.generic_data import _prompt

    user = "def f(x):\n    return x + 1\n"
    prefix = _prompt(user, "Explain what the code above does.")
    p = tok.encode(prefix, add_special_tokens=False)
    got = {}

    def fake(model, decode, prefixes, cont_len, *, seed, sampling=None, stop_ids=None, item_keys=None):
        for k, pre in zip(item_keys, prefixes):
            got[k] = list(pre)
        return [[tok.convert_tokens_to_ids("<|im_end|>")] for _ in prefixes]

    with mock.patch.object(D, "policy_continuations", fake):
        D.mixed_thinking_turns(None, "8B", tok, [p, p], [True, False], 64)
    item = ReasonItem(id="x", context=prefix[len("<|im_start|>user\n"):], question="", answer=None)
    assert got["0"] == build_ids(tok, item, thinking=True)[0]
    assert got["1"] == build_ids(tok, item, thinking=False)[0]
    assert tok.decode(got["1"][len(p):]) == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_distill_fit_on_selfstudy_uses_per_row_tails(tmp_path, monkeypatch):
    """distill_artifact on the prompts-only corpus (tiny CPU models): each doc = prompt + its row's tail + the policy
    turn, supervised = tail + turn; thinking-on rows sampled with the thinking settings, thinking-off rows after the
    empty think block with the non-thinking settings."""
    from kvt.calibration import FINEWEB_1K
    from kvt.distill import DistillConfig, distill_artifact
    from kvt.reason import SAMPLING, SAMPLING_NOTHINK

    h = importlib.import_module("test_distill_memory")
    _selfstudy(tmp_path, monkeypatch, _rows(6))
    models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
    base = h._base(3, 4, k=2, seed=3)
    cfg = DistillConfig(steps=2, eff_batch=2, eval_every=1, distill_docs=4, heldout_docs=2, distill_seq_len=48,
                        continuation_len=12, distill_rank=4, lr=1e-2, stopping="early_stop", lr_schedule="constant",
                        es_patience=100, data="reasoning:generic-selfstudy", continuation_mode="natural",
                        continuation_source="policy")

    class Tok(_ChatTok):
        def encode(self, text, add_special_tokens=False):
            return [i % h.VOCAB for i in super().encode(text)]

    calls, seen = [], {}

    def fake(model, decode, prefixes, cont_len, *, seed, sampling=None, stop_ids=None, item_keys=None):
        calls.append((sampling, cont_len, list(item_keys)))
        return [[11, 12, 5] for _ in prefixes]

    D = importlib.import_module("kvt.distill")
    orig = D.DocObjective.loss

    def spy(self_, doc, di, pure_kl=False):
        seen[di] = (list(doc), self_.cont_of(di))
        return orig(self_, doc, di, pure_kl)

    with mock.patch("kvt.registry.load_model", lambda name, **k: SimpleNamespace(model=models[name], tokenizer=Tok())), \
            mock.patch.object(D, "policy_continuations", fake), mock.patch.object(D.DocObjective, "loss", spy), \
            mock.patch.dict(os.environ, {"KVT_RESUME": "off"}):
        art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32", config=cfg)
    rows = _rows(6)
    order = rows[2:] + rows[:2]  # [*train, *held-out]
    on = [str(i) for i, r in enumerate(order) if r["thinking"]]
    off = [str(i) for i, r in enumerate(order) if not r["thinking"]]
    assert calls == [(SAMPLING, 12 - 3, on), (SAMPLING_NOTHINK, 12 - 5, off)]
    tok = Tok()
    for di, (doc, c) in seen.items():
        r = order[di]
        tail = [5 % h.VOCAB, 6, 7] + ([8, 8] if not r["thinking"] else [])
        assert doc == tok.encode(r["prefix"]) + tail + [11, 12, 5] and c == len(tail) + 3
    assert sorted(seen) == list(range(6))
    st = json.loads(art.metadata["distill_policy_natural"])
    assert set(st) == {"thinking_on", "thinking_off"} and st["thinking_off"]["n"] == len(off)


def test_g4_logic_variant_changes_only_learned_data():
    from kvt.generic_data import LOGIC_NAME, selfstudy_stage2, with_stage2_data
    from kvt.reasoning_corpus import policy_only
    from kvt.sweeps import diff

    g2 = selfstudy_stage2(_rc3ba4())
    g4 = with_stage2_data(g2, f"reasoning:{LOGIC_NAME}")
    assert set(diff(g2, g4)) == {"learned.data"} and policy_only(g4.learned.data)
    assert g4.run_hash() != g2.run_hash() and "data:generic-selfstudy-logic" in g4.slug()


def test_logic_layouts():
    from collections import Counter

    from kvt.generic_data import LOGIC75_NAME, LOGIC_NAME, _layout

    a, b = _layout(LOGIC_NAME, 1380), _layout(LOGIC75_NAME, 1380)
    assert Counter(a) == {"logic": 692, "code": 172, "dialogue": 172, "web": 172, "chat": 172}
    assert Counter(b) == {"logic": 1035, "code": 87, "dialogue": 86, "web": 86, "chat": 86}
    assert Counter(b[:100]) == {"logic": 75, "code": 7, "dialogue": 6, "web": 6, "chat": 6}


def test_text_variant_uses_row_responses(tmp_path, monkeypatch):
    """generic-selfstudy-text: a local corpus WITH responses -> the standard prompt-layout path (docs = prompt + the
    row's response capped at cont_len, natural split), no policy, no thinking flags; G2n8text-style config valid."""
    from kvt import reasoning_corpus as RC
    from kvt.generic_data import TEXT_NAME, selfstudy_path, selfstudy_stage2

    monkeypatch.setenv("KVT_SELFSTUDY_DIR", str(tmp_path))
    rows = [dict(r, response=" ".join(f"c{i}x{j}" for j in range(2 + i)), response_tokens=2 + i) for i, r in
            enumerate(_rows(6))]
    payload = "".join(json.dumps(r) + "\n" for r in rows).encode()
    selfstudy_path(TEXT_NAME).write_bytes(payload)
    monkeypatch.setitem(RC.CORPORA, TEXT_NAME, {**RC.CORPORA[TEXT_NAME], "rev": hashlib.sha256(payload).hexdigest()})
    tok = _ChatTok()
    tr, he, tc, hc = RC.distill_docs(f"reasoning:{TEXT_NAME}", tok, n_train=4, n_heldout=2, cont_len=5, max_len=48,
                                     mode="natural")
    assert he[1] == tok.encode(rows[1]["prefix"]) + tok.encode(rows[1]["response"])
    assert hc == [2, 3] and tc == [4, 5, 5, 5]  # whole response, capped at cont_len
    assert not RC.policy_only(f"reasoning:{TEXT_NAME}")
    assert RC.row_thinking(f"reasoning:{TEXT_NAME}", n_train=4, n_heldout=2) is None
    g2 = selfstudy_stage2(_rc3ba4())
    t = dataclasses.replace(g2, learned=dataclasses.replace(g2.learned, data=f"reasoning:{TEXT_NAME}",
                                                            continuation_source="next"), store_tag=None)
    assert "cont4096:natural data:generic-selfstudy-text" in t.slug()


def test_think_variant_flips_only_thinking(tmp_path, monkeypatch):
    """generic-selfstudy-think = v1 with thinking=True on every row; its config changes only learned.data."""
    from kvt import reasoning_corpus as RC
    from kvt.generic_data import THINK_NAME, build_selfstudy_think, selfstudy_stage2, with_stage2_data
    from kvt.sweeps import diff

    _selfstudy(tmp_path, monkeypatch, _rows(1380))
    meta = build_selfstudy_think(log=lambda m: None)
    monkeypatch.setitem(RC.CORPORA, THINK_NAME, {**RC.CORPORA[THINK_NAME], "rev": meta["sha256"]})
    v1, th = RC.selfstudy_rows("generic-selfstudy", 1380, None), RC.selfstudy_rows(THINK_NAME, 1380, None)
    assert all(t["thinking"] for t in th) and meta["flipped_rows"] == sum(not r["thinking"] for r in v1) == 828
    assert [{k: v for k, v in t.items() if k != "thinking"} for t in th] == \
        [{k: v for k, v in r.items() if k != "thinking"} for r in v1]
    g2 = selfstudy_stage2(_rc3ba4())
    h2 = with_stage2_data(g2, f"reasoning:{THINK_NAME}")
    assert set(diff(g2, h2)) == {"learned.data"} and RC.policy_only(h2.learned.data)


def test_nokk_variant_drops_only_kk_rows(tmp_path, monkeypatch):
    """generic-selfstudy-nokk = v1 minus its K&K rows (order kept); G2n8nokk's config changes learned.data and
    n_train / n_heldout by exactly the dropped rows (declared coupling)."""
    from kvt import reasoning_corpus as RC
    from kvt.generic_data import NOKK_NAME, build_selfstudy_nokk

    rows = _rows(1380)
    for i, r in enumerate(rows):
        r["source"] = ("kk" if i % 15 == 3 else "fld") if r["family"] == "puzzle" else r["family"]
    _selfstudy(tmp_path, monkeypatch, rows)
    meta = build_selfstudy_nokk(log=lambda m: None)
    monkeypatch.setitem(RC.CORPORA, NOKK_NAME, {**RC.CORPORA[NOKK_NAME], "rev": meta["sha256"]})
    got = RC.selfstudy_rows(NOKK_NAME, meta["n"], None)
    assert got == [r for r in rows if r["source"] != "kk"]
    assert meta["removed_heldout"] == sum(r["source"] == "kk" for r in rows[:100])
    assert meta["removed_heldout"] + meta["removed_train"] == sum(r["source"] == "kk" for r in rows)
    assert meta["n_heldout"] == 100 - meta["removed_heldout"] and meta["n_train"] + meta["n_heldout"] == meta["n"]


def test_kk_answer_check():
    from kvt.generic_data import kk_answer_correct

    gold = [["Zoey", "knight"], ["Luke", "knave"]]
    assert kk_answer_correct("<think>Zoey is a knave? no</think>\n\n(1) Zoey is a knight\n(2) Luke is a knave", gold)
    assert not kk_answer_correct("<think>x</think> Zoey is a knight and Luke is a knight.", gold)
    assert not kk_answer_correct("<think>x</think> Zoey is a knight.", gold)  # Luke missing
    assert kk_answer_correct("**Zoey** is a **knight**, Luke is a **knave**", gold)
