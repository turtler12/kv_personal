"""CPU tests for kvt/gen_deveval.py: prompt split, body extraction, split determinism (synthetic data)."""

from __future__ import annotations

from kvt import gen_deveval as G
from kvt.reason import ReasonItem, build_ids

PROMPT = ("Please complete the is_bool function based on the contexts above the function.\n\n"
          "The contexts above the function are:\n```Python\nimport re\n\n\ndef is_int(v):\n    return isinstance(v, int)\n"
          "\n\n\n```\n\nThe code to be completed is:\n```Python\ndef is_bool(val):\n\n    \"\"\"\n    Check bool.\n"
          "    \"\"\"\n```\n\nCompleted code:")


def test_split_prompt():
    ctx, q = G.split_prompt(PROMPT, "is_bool")
    assert ctx == "```Python\nimport re\n\n\ndef is_int(v):\n    return isinstance(v, int)\n\n\n\n```"
    assert q.startswith("Please complete the is_bool function based on the code above.\n\nThe code to be completed is:\n"
                        "```Python\ndef is_bool(val):")
    assert q.endswith("```\n\nCompleted code:")
    try:
        G.split_prompt(PROMPT, "other")
    except ValueError:
        pass
    else:
        raise AssertionError("wrong function name accepted")


class _Tok:  # character-level stand-in tokenizer
    def encode(self, s, add_special_tokens=False):
        return list(s)


def test_build_ids_split_is_the_fenced_context():
    ctx, q = G.split_prompt(PROMPT, "is_bool")
    it = ReasonItem(id="x.is_bool", context=ctx, question=q, answer=None)
    ids, split = build_ids(_Tok(), it, thinking=False)
    text = "".join(ids)
    assert text[:split] == "<|im_start|>user\n" + ctx + "\n\n"
    assert text[split:].startswith("Please complete the is_bool function based on the code above.")
    assert text.endswith("Completed code:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_extract_def_body_drops_docstring():
    reply = ("Here you go:\n```python\ndef is_bool(val):\n    \"\"\"Doc.\"\"\"\n    # check\n    return isinstance(val, bool)\n"
             "```\nDone.")
    kind, body = G.extract_body(reply, "is_bool")
    assert kind == "ok"
    assert body == "    # check\n    return isinstance(val, bool)\n" or body == "    return isinstance(val, bool)\n"


def test_extract_longest_block_and_python3_tag():
    reply = "```py\nx = 1\n```\ntext\n```python3\ndef f(a):\n    y = a + 1\n    return y\n```"
    kind, body = G.extract_body(reply, "f")
    assert kind == "ok" and body == "    y = a + 1\n    return y\n"


def test_extract_method_and_bare_body():
    reply = "```\n    def go(self, x):\n        return x * 2\n```"
    kind, body = G.extract_body(reply, "go")
    assert kind == "ok" and body.strip() == "return x * 2"
    kind, body = G.extract_body("```python\n    return 3\n```", "g")  # no def: the block is the body
    assert kind == "ok" and body.strip() == "return 3"


def test_extract_no_block_unparseable_empty():
    kind, body = G.extract_body("def h():\n    return 1\n", "h")
    assert kind == "no_block" and body.strip() == "return 1"
    assert G.extract_body("I cannot do that.", "h")[0] == "no_block"
    assert G.extract_body("```python\ndef h(:\n    return\n```", "h")[0] == "unparseable"
    assert G.extract_body("```python\ndef h():\n    \"\"\"Only doc.\"\"\"\n```", "h") == ("empty_body", "    pass\n")
    assert G.extract_body("```python\ndef h():\n    pass\n```", "h") == ("empty_body", "    pass\n")
    assert G.extract_body("```python\n```", "h")[0] == "empty_body"


def test_extract_one_line_def():
    kind, body = G.extract_body("```python\ndef k(x): return x + 1\n```", "k")
    assert kind == "ok" and body.strip() == "return x + 1"


def _items():
    out = []
    for r in range(30):
        repo = f"Topic/repo{r}"
        for i in range(3 + r % 25):
            out.append(ReasonItem(id=f"repo{r}.mod.f{i}", context=f"```Python\n# {repo} {i}\n```", question="q",
                                  answer=None, meta={"group": repo, "completion_path": f"{repo}/m{i % 3}.py",
                                                     "doc_id": f"d{r}-{i}"}))
    return out


def test_choose_eval_rule_and_determinism():
    items = _items()
    by_repo = {}
    for it in items:
        by_repo.setdefault(it.meta["group"], []).append(it)
    ev = G.choose_eval(by_repo, n=100, per_repo=10)
    assert len(ev) == 100
    assert [it.id for it in ev] == [it.id for it in G.choose_eval(dict(reversed(list(by_repo.items()))), n=100)]
    repos = [it.meta["group"] for it in ev]
    order = sorted(by_repo, key=G.order_key)
    seen = list(dict.fromkeys(repos))
    assert seen == order[:len(seen)]  # repository hash order
    for r in seen[:-1]:  # every complete repository: its first min(10, n) items in namespace-hash order
        want = sorted(by_repo[r], key=lambda it: G.order_key(it.id))[:10]
        assert [it.id for it in ev if it.meta["group"] == r] == [it.id for it in want]


def test_split_pool_by_repository():
    items = _items()
    by_repo = {}
    for it in items:
        by_repo.setdefault(it.meta["group"], []).append(it)
    ev = G.choose_eval(by_repo, n=100)
    eval_repos = {it.meta["group"] for it in ev}
    tr, va, vrep = G.split_pool(items, eval_repos)
    assert not ({it.meta["group"] for it in tr} | {it.meta["group"] for it in va}) & eval_repos
    assert {it.meta["group"] for it in va} == set(vrep)
    assert not {it.meta["group"] for it in tr} & set(vrep)
    assert len(tr) + len(va) == sum(len(v) for r, v in by_repo.items() if r not in eval_repos)
    tr2, va2, _ = G.split_pool(list(reversed(items)), eval_repos)
    assert [it.id for it in tr] == [it.id for it in tr2] and [it.id for it in va] == [it.id for it in va2]


def test_stage1_longest_per_file():
    a = ReasonItem(id="a", context="```Python\nx\n```", question="", answer=None,
                   meta={"completion_path": "R/f.py", "group": "R"})
    b = ReasonItem(id="b", context="```Python\nx\ny = 2\n```", question="", answer=None,
                   meta={"completion_path": "R/f.py", "group": "R"})
    c = ReasonItem(id="c", context="```Python\nz\n```", question="", answer=None,
                   meta={"completion_path": "R/g.py", "group": "R"})
    docs = G.stage1_docs([a, b, c])
    assert {d["from_item"] for d in docs} == {"b", "c"}
    assert [d["doc_id"] for d in docs] == sorted(d["doc_id"] for d in docs)
