"""Generic chat corpora for KVLingo (DistillStage data="reasoning:<corpus>[/<domain>]", kvt/reasoning_corpus.py):
config hashing / slugs / validation, rendering, 13-gram decontamination, the corpus build filters (domains, prefix cap,
transcript length), the doc layouts, and the fits: the chat data path feeds exactly the corpus docs, natural mode
supervises exactly each doc's response tokens, the batched path equals the per-doc path (CPU, tiny models)."""

import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[2]


def _generic():
    from kvt.runconfig import RunConfig

    return RunConfig.from_dict(json.loads((ROOT / "sweeps/1013_generic_kvlingo.json").read_text()))


class ChatConfigTest(unittest.TestCase):
    def test_unset_keeps_hash(self):
        rc = _generic()
        self.assertEqual(rc.run_hash(), "a11b3dc31fd7")
        d = rc.to_dict()["learned"]
        for k in ("chat_layout", "continuation_mode", "data"):
            self.assertNotIn(k, d)
        cfg = rc.stage_configs()[1]
        self.assertEqual((cfg.data, cfg.chat_layout, cfg.continuation_mode), ("corpus", "prompt", "fixed"))

    def _chat(self, **kw):
        from kvt.sweeps import vary

        rc = vary(vary(_generic(), "learned.context_len", 9216), "learned.continuation", 1024)
        for k, v in kw.items():
            rc = vary(rc, f"learned.{k}", v)
        return rc

    def test_data_hashed_slug_round_trip(self):
        from kvt.runconfig import RunConfig

        base = self._chat()
        am = self._chat(data="reasoning:am-qwen3")
        self.assertNotEqual(am.run_hash(), base.run_hash())
        self.assertIn("cont1024 data:am-qwen3 ", am.slug())
        self.assertNotIn(" on ", am.slug())
        self.assertEqual(am.learned_corpus, "reasoning:am-qwen3")
        nat = self._chat(data="reasoning:am-qwen3/chat", continuation_mode="natural")
        self.assertIn("cont1024:natural data:am-qwen3/chat", nat.slug())
        tr = self._chat(data="reasoning:am-qwen3/reasoning", chat_layout="transcript", draw_len=12288)
        self.assertIn("draw12288", tr.slug())
        self.assertIn("data:am-qwen3/reasoning:transcript", tr.slug())
        hashes = {am.run_hash(), nat.run_hash(), tr.run_hash()}
        self.assertEqual(len(hashes), 3)
        for rc in (am, nat, tr):
            d = json.loads(json.dumps(rc.to_dict()))
            self.assertEqual(RunConfig.from_dict(d).run_hash(), rc.run_hash())
        c = nat.stage_configs()[1]
        self.assertEqual((c.data, c.continuation_mode, c.chat_layout), ("reasoning:am-qwen3/chat", "natural", "prompt"))
        self.assertEqual(tr.stage_configs()[1].chat_layout, "transcript")

    def test_validation(self):
        from kvt.distill import DistillConfig

        bad = [dict(data="reasoning:nope"), dict(data="reasoning:am-qwen3/nope"), dict(data="fineweb2"),
               dict(continuation_mode="natural"), dict(chat_layout="transcript"),
               dict(data="reasoning:am-qwen3", prefix_mix=(16,), distill_seq_len=256),
               dict(data="reasoning:am-qwen3", continuation_source="repeat"),
               dict(data="reasoning:am-qwen3", chat_layout="transcript", continuation_source="policy",
                    continuation_mode="natural"),
               dict(data="reasoning:am-qwen3", continuation_len=1024, min_response=512),
               dict(min_response=1024),
               dict(data="reasoning:am-qwen3", distill_draw_len=4096),
               dict(data="reasoning:am-qwen3", chat_layout="transcript", continuation_mode="natural")]
        for kw in bad:
            with self.assertRaises(ValueError, msg=str(kw)):
                DistillConfig(**kw)
        DistillConfig(data="reasoning:am-qwen3/chat", chat_layout="transcript", prefix_mix=(16, 64),
                      distill_seq_len=256, distill_draw_len=4096)  # FineWeb-style knobs are fine in the transcript layout
        DistillConfig(data="reasoning:am-qwen3", continuation_source="policy", continuation_mode="natural",
                      continuation_len=4096, distill_seq_len=12288, min_response=1024)  # on-policy natural length
        with self.assertRaises(ValueError):
            self._chat(data="reasoning:am-qwen3", prefix_mix=(1024,))


class RenderDecontamTest(unittest.TestCase):
    def test_render_formats(self):
        from kvt import reasoning_corpus as RC

        p, s = RC.render_row("longalign", {"messages": [{"role": "user", "content": "DOC\n\nQ?"},
                                                        {"role": "assistant", "content": " A. "}]})
        self.assertEqual(p, "<|im_start|>user\nDOC\n\nQ?")
        self.assertEqual(s, "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nA.<|im_end|>")
        self.assertIsNone(RC.render_messages([{"role": "user", "content": "x"}]))
        p, s = RC.render_row("am-qwen3", {"conversations": [
            {"from": "human", "value": "Q"},
            {"from": "assistant", "value": "<think>R</think><answer>A</answer>"}]})
        self.assertEqual(p, "<|im_start|>user\nQ")
        self.assertEqual(s, "<|im_end|>\n<|im_start|>assistant\n<think>\nR\n</think>\n\nA<|im_end|>")

    def test_row_category(self):
        from kvt.reasoning_corpus import parse_data, row_category

        row = lambda c: {"conversations": [{"from": "human", "info": {"category": c}}, {"from": "assistant"}]}
        self.assertEqual(row_category("am-qwen3", row("Math"), "other"), "math")
        self.assertEqual(row_category("am-qwen3", row("instruction follow"), "if"), "if")  # unknown -> file name
        self.assertEqual(parse_data("reasoning:am-qwen3/chat"), ("am-qwen3", "chat"))
        self.assertEqual(parse_data("longalign"), ("longalign", None))

    def test_13gram_rule(self):
        import numpy as np

        from kvt.reasoning_corpus import contaminated, gram_hashes

        words = [f"w{i}" for i in range(40)]
        ev = gram_hashes("intro " + " ".join(words[:20]) + " outro")
        self.assertEqual(ev.dtype, np.uint64)
        self.assertTrue(contaminated("X " + " ".join(words[5:18]).upper() + " Y", ev))  # 13 shared words, any case
        self.assertFalse(contaminated("X " + " ".join(words[5:17]) + " Y", ev))  # only 12
        self.assertFalse(contaminated("short", ev))


class _Tok:
    """Character tokenizer: one id per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 997 for ch in text]


def _rows():
    """(file, category, prefix, response) rows of a fake corpus: chat / reasoning categories, various lengths."""
    spec = [("math", "math", 6, 30), ("other", "other", 4, 3), ("if", "instruction follow", 12, 20),
            ("code", "code", 40, 25), ("multiturn", "multiturn", 5, 9), ("science", "science", 3, 12),
            ("other", "other", 7, 40), ("math", "math", 2, 2)]
    out = []
    for i, (f, cat, p, r) in enumerate(spec):
        conv = [{"from": "human", "value": f"{chr(65 + i)}" * p, "info": {"category": cat}},
                {"from": "assistant", "value": f"<think>{'r' * r}</think><answer>{chr(97 + i)}</answer>"}]
        out.append((f, i, json.dumps({"conversations": conv})))
    return out


class BuildTest(unittest.TestCase):
    def _build(self, n, **kw):
        from kvt import reasoning_corpus as RC

        def batches(name, keys, seed, workers, *a):
            yield {k: 1.0 for k in keys}
            yield [r for r in _rows() if r[0] in keys]

        with mock.patch.object(RC, "_stream_batches", batches), \
                mock.patch.object(RC, "eval_gram_hashes", lambda: RC.gram_hashes(" ".join(["Z"] * 20))):
            return RC.build("am-qwen3", _Tok(), n, **kw)

    def test_filters_and_domains(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KVT_ROOT": tmp}):
            tail = len("<|im_end|>\n<|im_start|>assistant\n<think>\n") + len("\n</think>\n\n") + 1 + len("<|im_end|>")
            rows = self._build(3, min_response=tail + 9, max_prefix=len("<|im_start|>user\n") + 10)
            self.assertEqual([r["start"] for r in rows], [0, 4, 5])  # resp>=9, prompt<=10 (code 40 / if 12 too long)
            chat = self._build(2, min_response=1, max_prefix=None, domain="chat")
            self.assertEqual([r["category"] for r in chat], ["other", "if"])  # "instruction follow" -> file "if"
            self.assertTrue(all(r["file"] in ("other", "multiturn", "if") for r in chat))
            reas = self._build(1, min_response=1, max_prefix=None, domain="reasoning", min_total=60 + tail)
            self.assertEqual([r["start"] for r in reas], [3])  # the only math/code/science transcript >= 60 + tail
            mc = self._build(3, min_response=1, max_prefix=None, domain="mathcode")  # stratified math, code, math, ...
            self.assertEqual([(r["start"], r["category"]) for r in mc], [(0, "math"), (3, "code"), (7, "math")])
            with self.assertRaises(RuntimeError):  # a 4th row needs a 2nd code row
                self._build(4, min_response=1, max_prefix=None, domain="mathcode")
            again = self._build(1, min_response=1, max_prefix=None, domain="chat")  # stored build, prefix-stable
            self.assertEqual(again, chat[:1])
            with self.assertRaises(RuntimeError):  # not enough rows pass
                self._build(50, min_response=1, max_prefix=None, domain="chat")

    def test_contaminated_row_dropped(self):
        from kvt import reasoning_corpus as RC

        def batches(name, keys, seed, workers, *a):
            yield {k: 1.0 for k in keys}
            yield [r for r in _rows() if r[0] in keys]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KVT_ROOT": tmp}), \
                mock.patch.object(RC, "_stream_batches", batches), \
                mock.patch.object(RC, "eval_gram_hashes", lambda: None), \
                mock.patch.object(RC, "contaminated", lambda text, g: "AAAAAA" in text):
            rows = RC.build("am-qwen3", _Tok(), 2, min_response=1, max_prefix=None)
        self.assertEqual([r["start"] for r in rows], [1, 2])  # row 0 (prompt AAAAAA) is contaminated


class DocsTest(unittest.TestCase):
    ROWS = [{"prefix": "P" * p, "response": "R" * r, "category": "math"} for p, r in
            ((3, 10), (5, 4), (2, 30), (8, 6), (1, 12))]

    def _docs(self, **kw):
        from kvt import reasoning_corpus as RC

        got = {}

        def fake_build(name, tok, n, **a):
            got.update(a, name=name, n=n)
            return self.ROWS[:n]

        with mock.patch.object(RC, "build", fake_build):
            out = RC.distill_docs("reasoning:am-qwen3/reasoning", _Tok(), n_train=3, n_heldout=2, **kw)
        return out, got

    def test_fixed_prompt(self):
        (tr, he, tc, hc), a = self._docs(cont_len=4, max_len=12)
        self.assertEqual((a["name"], a["domain"], a["min_response"], a["max_prefix"], a["min_total"], a["n"]),
                         ("am-qwen3", "reasoning", 4, 8, 0, 5))
        self.assertEqual([len(d) for d in he + tr], [7, 9, 6, 12, 5])  # prefix + the first 4 response tokens
        self.assertEqual(tc + hc, [4] * 5)
        self.assertEqual(he[0], [ord("P")] * 3 + [ord("R")] * 4)  # held-out = the FIRST rows

    def test_natural_prompt(self):
        (tr, he, tc, hc), a = self._docs(cont_len=8, max_len=20, mode="natural")
        self.assertEqual((a["min_response"], a["max_prefix"]), (1, 12))
        _, b = self._docs(cont_len=8, max_len=20, mode="natural", min_response=4)  # same rows as fixed 4 / cap 12
        _, f = self._docs(cont_len=4, max_len=16, mode="fixed")
        self.assertEqual((b["min_response"], b["max_prefix"]), (f["min_response"], f["max_prefix"]))
        with self.assertRaises(ValueError):
            self._docs(cont_len=8, max_len=20, mode="fixed", min_response=4)
        self.assertEqual(hc + tc, [8, 4, 8, 6, 8])  # min(response, cap)
        self.assertEqual([len(d) for d in he + tr], [11, 9, 10, 14, 9])

    def test_transcript(self):
        (tr, he, tc, hc), a = self._docs(cont_len=3, max_len=6, layout="transcript", draw_len=9)
        self.assertEqual((a["min_response"], a["max_prefix"], a["min_total"]), (1, None, 9))
        self.assertEqual([len(d) for d in he + tr], [6] * 5)  # whole transcript truncated to max_len
        self.assertEqual(he[1], [ord("P")] * 5 + [ord("R")])
        self.assertEqual(tc + hc, [3] * 5)
        with self.assertRaises(ValueError):
            self._docs(cont_len=3, max_len=6, layout="transcript", mode="natural")


class _TailTok:
    TAIL_IDS = [5, 6, 7]  # 5 = <|im_end|> (TAIL starts with it)
    SPECIAL = {"<|im_end|>": 5, "<|endoftext|>": 9}
    eos_token_id = 5
    unk_token_id = None

    def convert_tokens_to_ids(self, t):
        return self.SPECIAL[t]

    def encode(self, text, add_special_tokens=False):
        from kvt.reasoning_corpus import TAIL

        assert text == TAIL
        return list(self.TAIL_IDS)


class ChatFitTest(unittest.TestCase):
    """distill_artifact on a chat corpus (tiny CPU models): the corpus docs are what the objective sees; natural mode
    supervises exactly each doc's own span (student + teacher logits over conts[i] positions)."""

    LENS = [(30, 8), (30, 5), (40, 3), (24, 8), (30, 5), (30, 8)]  # (doc tokens, supervised) train 4, held-out 2

    def _run(self, env, mode="natural", **kw):
        from kvt.calibration import FINEWEB_1K
        from kvt.distill import DistillConfig, distill_artifact

        h = importlib.import_module("test_distill_memory")
        models = {"S": h._model(3, seed=1, hidden=48), "T": h._model(4, seed=2, hidden=64)}
        g = torch.Generator().manual_seed(7)
        docs = [torch.randint(0, h.VOCAB, (n,), generator=g).tolist() for n, _ in self.LENS]
        conts = [c for _, c in self.LENS] if mode == "natural" else [8] * len(docs)
        base = h._base(3, 4, k=2, seed=3)
        cfg = DistillConfig(steps=4, eff_batch=4, eval_every=1, distill_docs=4, heldout_docs=2, distill_seq_len=48,
                            continuation_len=8, distill_rank=4, lr=1e-2, stopping="early_stop",
                            lr_schedule="constant", es_patience=100, data="reasoning:am-qwen3",
                            continuation_mode=mode, **kw)
        calls, seen = {}, []
        D = importlib.import_module("kvt.distill")
        orig_loss, orig_kl = D.DocObjective.loss, D.full_forward_kl

        def fake_docs(data, tok, **kw):
            calls.update(kw, data=data)
            return docs[:4], docs[4:], conts[:4], conts[4:]

        def spy_kl(t, s, w=None):
            seen.append(("kl", int(t.shape[-2]), int(s.shape[-2])))
            return orig_kl(t, s, w)

        def spy_loss(self_, doc, di, pure_kl=False):
            seen.append(("doc", di, len(doc)))
            return orig_loss(self_, doc, di, pure_kl)

        torch.manual_seed(0)
        with mock.patch("kvt.registry.load_model", lambda name, **k: SimpleNamespace(model=models[name],
                                                                                       tokenizer=_TailTok())), \
                mock.patch("kvt.reasoning_corpus.distill_docs", fake_docs), \
                mock.patch("kvt.calibration.disjoint_docs", side_effect=AssertionError("FineWeb drawn")), \
                mock.patch.object(D, "full_forward_kl", spy_kl), \
                mock.patch.object(D.DocObjective, "loss", spy_loss), \
                mock.patch.dict(os.environ, {"KVT_RESUME": "off", **env}):
            art = distill_artifact("S", "T", base, k=2, calibration=FINEWEB_1K, device="cpu", dtype="float32",
                                   config=cfg)
        return art, calls, seen, conts

    def test_natural_supervises_each_response(self):
        art, calls, seen, conts = self._run({})
        self.assertEqual(calls["mode"], "natural")
        self.assertEqual((calls["cont_len"], calls["max_len"], calls["layout"]), (8, 48, "prompt"))
        self.assertEqual(art.metadata["distill_continuation_mode"], "natural")
        n_doc = 0
        for i, ev in enumerate(seen):
            if ev[0] == "doc":
                di = ev[1]
                kl = seen[i + 1]
                self.assertEqual(kl[0], "kl")
                self.assertEqual(kl[1:], (conts[di], conts[di]))  # teacher and student over the doc's own span
                n_doc += 1
        self.assertEqual(n_doc, 4 * 4 + 2 * 5)  # 4 steps x 4 docs + 2 held-out x (step 0 + 4 checks)

    def test_fixed_chat_docs(self):
        _art, calls, seen, _ = self._run({}, mode="fixed")
        self.assertEqual(calls["mode"], "fixed")
        self.assertTrue(all(ev[1:] == (8, 8) for ev in seen if ev[0] == "kl"))

    def test_batched_matches_per_doc(self):
        es = importlib.import_module("test_early_stop")
        ref, *_ = self._run({})
        bat, *_ = self._run({"KVT_DISTILL_BATCH": "4", "KVT_DISTILL_EVAL_BATCH": "2"})
        self.assertTrue(es._same(ref, bat, 1e-4))
        ca, cb = json.loads(ref.metadata["distill_es_curve"]), json.loads(bat.metadata["distill_es_curve"])
        for k in ca:
            self.assertAlmostEqual(ca[k], cb[k], delta=1e-4 * max(1.0, abs(ca[k])))

    def test_policy_samples_thinking_after_tail(self):
        from kvt.reason import SAMPLING

        calls = []

        def fake(model, decode, prefixes, cont_len, *, seed, sampling=None):
            calls.append(([list(p) for p in prefixes], cont_len, sampling))
            return [[(i + j) % 5 + 10 for j in range(cont_len)] for i in range(len(prefixes))]

        with mock.patch("kvt.distill.policy_continuations", fake):
            _art, _c, seen, _ = self._run({}, mode="fixed", continuation_source="policy")
        prefixes, cont, sampling = calls[0]
        self.assertEqual((cont, sampling), (8 - 3, SAMPLING))  # TAIL (3 ids here) + 5 sampled = 8 supervised
        self.assertTrue(all(p[-3:] == _TailTok.TAIL_IDS for p in prefixes))
        self.assertEqual([len(p) for p in prefixes], [n - 8 + 3 for n, _ in self.LENS])
        self.assertTrue(all(ev[1:] == (8, 8) for ev in seen if ev[0] == "kl"))

    def test_policy_natural_supervises_tail_plus_turn(self):
        """policy + natural: B samples after prompt + TAIL with the chat stop ids, budget continuation_len - len(TAIL);
        each doc = prompt + TAIL + its sample (stop token included when it stopped), supervised = exactly TAIL + sample."""
        from kvt.reason import SAMPLING

        calls, samples = [], []

        def fake(model, decode, prefixes, cont_len, *, seed, sampling=None, stop_ids=None):
            calls.append(([list(p) for p in prefixes], cont_len, sampling, stop_ids, seed))
            for i in range(len(prefixes)):  # stopped turns of 1..4 tokens (ending in <|im_end|> / <|endoftext|>), capped
                n = [3, cont_len, 1, 4, cont_len, 2][i]
                body = [(i + j) % 4 + 10 for j in range(n)]
                if n < cont_len:
                    body[-1] = 5 if i % 2 == 0 else 9
                samples.append(body)
            return [list(c) for c in samples]

        docs_seen = {}
        D = importlib.import_module("kvt.distill")
        orig = D.DocObjective.loss

        def spy(self_, doc, di, pure_kl=False):
            docs_seen[di] = (list(doc), self_.cont_of(di))
            return orig(self_, doc, di, pure_kl)

        with mock.patch("kvt.distill.policy_continuations", fake), mock.patch.object(D.DocObjective, "loss", spy):
            art, _c, seen, conts = self._run({}, mode="natural", continuation_source="policy")
        (prefixes, cont, sampling, stop, seed), = calls
        self.assertEqual((cont, sampling, stop, seed), (8 - 3, SAMPLING, {5, 9}, 0))
        prompts = [p[:-3] for p in prefixes]
        self.assertTrue(all(p[-3:] == _TailTok.TAIL_IDS for p in prefixes))
        self.assertEqual([len(p) for p in prompts], [n - c for n, c in self.LENS])  # prompt = doc minus its response
        want = [3 + len(c) for c in samples]
        for di, (doc, c) in docs_seen.items():
            self.assertEqual(doc, prompts[di] + _TailTok.TAIL_IDS + samples[di])
            self.assertEqual(c, want[di])
            self.assertEqual(doc[-c:], _TailTok.TAIL_IDS + samples[di])  # supervised = TAIL + the whole sample
        self.assertEqual(sorted(docs_seen), list(range(6)))
        self.assertEqual(docs_seen[0][0][-1], 5)  # a stopped turn ends with its stop token
        n_kl = [ev[1:] for ev in seen if ev[0] == "kl"]
        self.assertEqual(sorted(set(n_kl)), sorted({(w, w) for w in want}))
        st = json.loads(art.metadata["distill_policy_natural"])
        self.assertEqual((st["n"], st["stopped"], st["capped"], st["cap"]), (6, 4, 2, 5))

    def test_policy_natural_store_and_stream(self):
        """policy_continuations with stop_ids: generate gets the stop set and keeps loops; the store key / file name
        differ from the fixed-length entry, whose key is unchanged; the per-row stream is a prefix of a longer one."""
        from kvt import distill as D
        from kvt.reason import _uniforms

        got = []

        def fake_generate(model, jobs, *, slots, cache_len, stop_ids, on_done, sampling, label, stop_loops, compiled=False):
            got.append((set(stop_ids), stop_loops))
            for j in jobs:
                g = [11] * j.budget if (j.key % 2 or not stop_ids) else [11, 12, min(stop_ids)]
                on_done(j, g, bool(stop_ids) and j.key % 2 == 0)

        prefixes = [[1, 2, 3], [4, 5]]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"KVT_POLICY_STORE": tmp}), \
                mock.patch("kvt.reason.generate", fake_generate):
            fixed = D.policy_continuations(None, "8B", prefixes, 4, seed=0)
            nat = D.policy_continuations(None, "8B", prefixes, 4, seed=0, stop_ids={5, 9})
            files = sorted(p.name for p in Path(tmp).iterdir())
            again = D.policy_continuations(None, "8B", prefixes, 4, seed=0, stop_ids={5, 9})  # from the store
            rec = json.loads((Path(tmp) / files[1]).read_text())
        self.assertEqual(got, [(set(), False), ({5, 9}, False)])
        self.assertEqual(fixed, [[11] * 4, [11] * 4])
        self.assertEqual(nat, [[11, 12, 5], [11] * 4])
        self.assertEqual(again, nat)
        self.assertEqual(files, ["8B-c4-n2-05d1abbca87bcb9e.json",  # the fixed key as before stop_ids existed
                                 f"8B-c4-stop-n2-{files[1].rsplit('-', 1)[1][:-5]}.json"])
        self.assertNotEqual(files[1].rsplit("-", 1)[1], "05d1abbca87bcb9e.json")
        self.assertEqual((rec["stop"], rec["stats"]["stopped"], rec["stats"]["capped"]), ([5, 9], 1, 1))
        for s in (0, 7, 2 ** 62 + 5):  # token t uses uniform t whatever the budget (1k arm vs the 4k natural cap)
            self.assertEqual(_uniforms(s, 4091)[:1019], _uniforms(s, 1019))

    def test_shorter_natural_policy_reuses_a_compatible_larger_cap(self):
        from kvt import distill as D

        prefixes = [[1, 2, 3], [4, 5]]
        stop_ids = {5, 9}

        def fake_generate(model, jobs, *, on_done, **_kwargs):
            del model
            for job in jobs:
                sample = [11, 12, 13, 14, 5] if job.key == 0 else [21] * job.budget
                on_done(job, sample, job.key == 0)

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, {"KVT_POLICY_STORE": tmp}
        ), mock.patch("kvt.reason.generate", fake_generate):
            longer = D.policy_continuations(
                None, "8B", prefixes, 6, seed=0, stop_ids=stop_ids
            )
            with mock.patch("kvt.reason.generate", side_effect=AssertionError("must reuse store")):
                shorter = D.policy_continuations(
                    None, "8B", prefixes, 4, seed=0, stop_ids=stop_ids
                )
                again = D.policy_continuations(
                    None, "8B", prefixes, 4, seed=0, stop_ids=stop_ids
                )

        self.assertEqual(longer, [[11, 12, 13, 14, 5], [21] * 6])
        self.assertEqual(shorter, [[11, 12, 13, 14], [21] * 4])
        self.assertEqual(again, shorter)

    def test_resume_key_unchanged_for_defaults(self):
        from kvt import distill as D

        got = {}
        with mock.patch("kvt.resume.ResumeState", lambda p, d, name, fields: got.update(fields) or name):
            D.distill_resume_state("S", "T", SimpleNamespace(digest=lambda: "b"), cfg=D.DistillConfig(), docs=[[1, 2]],
                                   n_train=1, dtype="float32", device="cpu")
        self.assertNotIn("chat_layout", got["cfg"])
        self.assertNotIn("continuation_mode", got["cfg"])
        self.assertNotIn("min_response", got["cfg"])


if __name__ == "__main__":
    unittest.main()
