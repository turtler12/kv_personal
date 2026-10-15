"""1015 fine-tune vs transfer: CPU checks of kvt/sft_small.py (targets, masking, folds, schedule) and the task-stage-2
variants (trace_target / trace_loss: hashed only when set; CE target indexing)."""

import json
from pathlib import Path

import pytest

from kvt import sft_small as S
from kvt.reason import ReasonItem

ROOT = Path(__file__).resolve().parents[2]


class FakeTok:
    def encode(self, text, add_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            if text.startswith("<|im_end|>", i):
                out.append(1000)
                i += len("<|im_end|>")
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": 1000}[t]


def test_existing_task_config_hashes_unchanged_and_variants_differ():
    from kvt.runconfig import RunConfig

    try:
        from kvt.gen_deveval import scorable_ids

        scorable_ids()
    except FileNotFoundError:
        pytest.skip("needs the DevEval / QMSum task files (pod)")

    for key, want in (("deveval", "90962817986b"), ("qmsum", "4b3e9ddea946")):
        d = json.loads((ROOT / f"sweeps/1013_task_{key}_kvlingo.json").read_text())
        rc = RunConfig.from_dict(d)
        assert rc.run_hash() == want
        assert "trace_target" not in json.dumps(rc.to_dict())
    from dataclasses import replace

    gold = replace(rc, learned=replace(rc.learned, trace_target="gold"))
    ce = replace(rc, learned=replace(rc.learned, trace_target="gold", trace_loss="ce"))
    hashes = {rc.run_hash(), gold.run_hash(), ce.run_hash()}
    assert len(hashes) == 3
    assert "targets:gold" in gold.slug() and "trace-loss:ce" in ce.slug()
    assert RunConfig.from_dict(ce.to_dict()).run_hash() == ce.run_hash()
    _a, cfg = ce.stage_configs()
    assert (cfg.trace_target, cfg.trace_loss) == ("gold", "ce")
    with pytest.raises(ValueError):
        replace(rc.learned, trace_loss="mse")


def test_ce_targets_are_the_trace_tokens():
    from kvt.task_stage2 import build_trace_items

    tok = FakeTok()
    it = ReasonItem(id="x", context="ctx", question="q?", answer=None, meta={"doc_id": "d"})
    items, _info = build_trace_items(tok, [it], {"x": {"id": "x", "text": "abc<|im_end|>", "finished": True}}, 1024,
                                     thinking=False)
    t = items[0]
    start = t.split + t.q_len
    assert list(t.ids[start:start + t.t_len]) == tok.encode("abc")
    cont = t.ids[t.split:]
    rows = t.rows  # row j of the continuation predicts cont[j + 1]
    assert list(cont[rows.start + 1:rows.stop + 1]) == tok.encode("abc")


def test_build_example_masks_prompt_and_appends_stop():
    tok = FakeTok()
    it = ReasonItem(id="x", context="ctx", question="q?", answer=None, meta={})
    ids, n = S.build_example(tok, it, {"text": "ans<|im_end|>", "finished": True})
    assert n == 4 and ids[-4:] == tok.encode("ans") + [1000]
    ids2, n2 = S.build_example(tok, it, {"text": "trunc", "finished": False})
    assert n2 == 5 and ids2[-5:] == tok.encode("trunc")
    from kvt.reason import build_ids

    assert ids[:-4] == build_ids(tok, it, thinking=False)[0]


def test_deveval_gold_text_roundtrips_through_the_extractor():
    from kvt.gen_deveval import extract_body
    from kvt.reason import final_part

    q = ("Please complete the f function based on the code above.\n\nThe code to be completed is:\n```Python\n"
         "    def f(self, x):\n\n        \"\"\"Doc.\"\"\"\n```\n\nCompleted code:")
    it = ReasonItem(id="pkg.mod.C.f", context="c", question=q, answer=None, meta={})
    body = "        y = x + 1\n        return y\n"
    text = S.deveval_gold_text(it, body) + "<|im_end|>"
    assert text.startswith("```python\n    def f(self, x):")
    kind, got = extract_body(final_part(text), "f")
    assert kind == "ok"
    import textwrap

    assert textwrap.dedent(got) == textwrap.dedent(body)  # the extractor dedents (as for every model reply)


def test_cosine_schedule():
    lrs = [S.cosine_lr(s, 100, 5, 1e-5) for s in range(100)]
    assert lrs[0] == pytest.approx(2e-6) and lrs[4] == pytest.approx(1e-5)
    assert max(lrs) == pytest.approx(1e-5) and lrs[-1] < 1e-8 + 1e-5 * 0.001
    assert S.epoch_order(10, 0, 1) != S.epoch_order(10, 0, 2) and S.epoch_order(10, 0, 1) == S.epoch_order(10, 0, 1)


def test_cv_folds_balanced_and_grouped(monkeypatch):
    items = [ReasonItem(id=f"i{g}_{k}", context="", question="", answer=None, meta={"group": f"r{g}"})
             for g in range(13) for k in range(g + 1)]
    monkeypatch.setattr(S, "pool_items", lambda bench: items)
    S.cv_assignment.cache_clear()
    folds = [S.cv_items("toy", f) for f in range(4)]
    assert sum(map(len, folds)) == len(items)
    for f in range(4):
        groups = {it.meta["group"] for it in folds[f]}
        rest = {it.meta["group"] for it in S.cv_items("toy", f, held_out=False)}
        assert not groups & rest
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 13
    S.cv_assignment.cache_clear()
