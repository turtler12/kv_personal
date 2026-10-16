"""1015 F1-aug: synthetic DevEval-format training items from the TRAIN repositories' own source (data-scale test of the
fine-tuned 1.7B; plan §11 round-1 decision 1).

DevEval's local-completion prompt (verified against all 520 official train + val prompts: ``check``; CRLF files are
rendered with LF, multi-line Functionality / Arguments are indented line by line, empty lines stay empty):
  context  = "```Python\\n" + <file lines before the signature line> + "\\n```"
  question = "Please complete the <f> function based on the code above.\\n\\nThe code to be completed is:\\n```Python\\n"
             + <signature lines> + "\\n" + <docblock> + "\\n```\\n\\nCompleted code:"
  docblock = I + '\"\"\"' / I + <Functionality> / I + "Input-Output Arguments" / I + <each Arguments line> / I + '\"\"\"'
             (I = the item's body indent; DevEval writes Functionality / Arguments, ``data.jsonl`` "requirement")
Synthetic items: every function / method (not nested in a function) of a non-test ``.py`` file of a TRAIN repository
(task split, never a val or eval repository) with a docstring and a 2-80-line body (first statement after the docstring
to the end of the def), whose body does not overlap any of the 1,825 DevEval items and whose docstring / body has no
``` fence; the prompt uses the template above
with the function's OWN docstring: Functionality = its non-field lines joined, Arguments = its ``:param / :return /
:rtype / :raises / :type`` lines (else one ":param <name>:" per argument); gold = the real body (the same fenced
target format as kvt.sft_small.deveval_gold_text). Prefill span <= 28,000 tokens (the DevEval rule). Selection: per
repository in a seeded order, round robin over repositories until ``cap`` items (balanced). Source = the pinned HF
Source_Code.tar.gz (never the live harness tree, which the scorer edits in place).

    python -m kvt.deveval_aug check                     # gate: the builder regenerates the official prompts
    python -m kvt.deveval_aug build --cap 3632 --out <items.jsonl>
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import random
import sys
import tarfile
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any

FIELDS = (":param", ":return", ":rtype", ":raises", ":type", ":yield")


def docblock(indent: int, functionality: str, arguments: str) -> str:
    """Every line of Functionality / Arguments indented; an empty line stays empty (DevEval's own rendering)."""
    ind = " " * indent
    block = lambda t: "\n".join(ind + ln if ln.strip() else "" for ln in t.split("\n"))  # noqa: E731
    return f'{ind}"""\n{block(functionality)}\n{ind}Input-Output Arguments\n{block(arguments)}\n{ind}"""'


def prompt_parts(lines: list[str], sig_start: int, sig_end: int, name: str, indent: int, functionality: str,
                 arguments: str) -> tuple[str, str]:
    """(context, question) in DevEval's format; ``lines`` keep their newlines, positions are 1-based inclusive."""
    before = "".join(lines[:sig_start - 1])
    sig = "".join(lines[sig_start - 1:sig_end])
    context = "```Python\n" + before + "\n```"
    question = (f"Please complete the {name} function based on the code above.\n\nThe code to be completed is:\n"
                f"```Python\n{sig}\n{docblock(indent, functionality, arguments)}\n```\n\nCompleted code:")
    return context, question


def source_files(prefixes: set[str]) -> dict[str, str]:
    """completion_path -> text of every .py file under the given repository paths, from the pinned Source_Code tar."""
    from .gen_deveval import HF_FILES, hf_dir

    out = {}
    with tarfile.open(hf_dir() / HF_FILES[0]) as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".py"):
                continue
            rel = m.name.split("Source_Code/", 1)[-1]
            if any(rel.startswith(p + "/") for p in prefixes):
                f = tf.extractfile(m)
                if f is not None:
                    out[rel] = f.read().decode("utf-8", errors="replace").replace("\r\n", "\n")  # as DevEval's prompts
    return out


def _rows() -> dict[str, dict]:
    from .gen_deveval import _data_rows

    return {r["namespace"]: r for r in _data_rows()}


def check(a: argparse.Namespace) -> int:
    """Gate (a): regenerate every official train + val prompt from the source + its requirement; string equality."""
    from .taskdata import task_items

    rows = _rows()
    items = task_items("deveval", "train") + task_items("deveval", "val")
    files = source_files({rows[it.id]["project_path"] for it in items})
    same = 0
    diffs = []
    for it in items:
        r = rows[it.id]
        lines = files[r["completion_path"]].splitlines(keepends=True)
        ss, se = r["signature_position"]
        ctx, q = prompt_parts(lines, ss, se, it.id.split(".")[-1], r["indent"], r["requirement"]["Functionality"],
                              r["requirement"]["Arguments"])
        if ctx == it.context and q == it.question:
            same += 1
        else:
            diffs.append((it.id, ctx == it.context, q == it.question))
    print(f"[deveval_aug] check: {same}/{len(items)} official prompts regenerated exactly; diffs {diffs[:10]}")
    return 0 if same == len(items) else 1


def _is_test(path: str) -> bool:
    parts = path.split("/")
    name = parts[-1]
    return (name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" or name == "setup.py"
            or any(p in ("test", "tests", "testing", "docs", "doc", "examples", "example", "benchmarks") for p in parts))


def _doc_fields(doc: str, node: Any) -> tuple[str, str]:
    lines = inspect.cleandoc(doc).split("\n")
    fields = [ln.strip() for ln in lines if ln.strip().startswith(FIELDS)]
    rest = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith(FIELDS)]
    func = " ".join(rest)
    if not fields:
        args = [x.arg for x in (node.args.posonlyargs + node.args.args + node.args.kwonlyargs)]
        args += [node.args.vararg.arg] if node.args.vararg else []
        args += [node.args.kwarg.arg] if node.args.kwarg else []
        fields = [f":param {x}:" for x in args] or [":param: No input parameters."]
    return func, "\n".join(fields)


def candidates(path: str, text: str, taken: list[tuple[int, int]]) -> list[dict]:
    """Synthetic items of one file (module doc rules)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines(keepends=True)
    out = []

    def visit(node: Any, cls: list[str], in_func: bool) -> None:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                visit(ch, cls + [ch.name], in_func)
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not in_func:
                    add(ch, cls)
                visit(ch, cls, True)

    def add(fn: Any, cls: list[str]) -> None:
        body = fn.body
        if len(body) < 2 or not (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                                 and isinstance(body[0].value.value, str)):
            return
        doc = body[0].value.value
        first = body[1]
        bs, be = first.lineno, fn.end_lineno
        sig_end = fn.body[0].lineno - 1  # the signature = the def line(s) up to the docstring
        if not (2 <= be - bs + 1 <= 80) or sig_end < fn.lineno or not doc.strip():
            return
        if "```" in doc or "```" in "".join(lines[fn.lineno - 1:be]):  # a fence inside would break the target block
            return
        if any(not (be < s or bs > e) for s, e in taken):
            return
        indent = len(lines[bs - 1]) - len(lines[bs - 1].lstrip())
        if indent == 0:
            return
        func, args = _doc_fields(doc, fn)
        if not func:
            return
        ctx, q = prompt_parts(lines, fn.lineno, sig_end, fn.name, indent, func, args)
        mod = path[:-3].replace("/", ".")
        ns = ".".join([mod, *cls, fn.name])
        out.append({"id": "aug:" + ns + f"@{fn.lineno}", "completion_path": path, "name": fn.name,
                    "signature_position": [fn.lineno, sig_end], "body_position": [bs, be], "indent": indent,
                    "context": ctx, "question": q, "body": "".join(lines[bs - 1:be])})

    visit(tree, [], False)
    return out


def build(a: argparse.Namespace) -> int:
    from .reason import ReasonItem
    from .sft_small import deveval_gold_text
    from .taskdata import _tokenizer_count, prefill_text, task_items

    rows = _rows()
    train = task_items("deveval", "train")
    repos = sorted({it.meta["group"] for it in train})
    val_eval = {it.meta["group"] for it in task_items("deveval", "val")}
    from .gen_deveval import eval_items

    val_eval |= {it.meta["group"] for it in eval_items()}
    if set(repos) & val_eval:
        raise SystemExit("train repositories overlap val / eval repositories")
    taken: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in rows.values():
        taken[r["completion_path"]].append(tuple(r["body_position"]))
    files = source_files(set(repos))
    count = _tokenizer_count()
    per_repo: dict[str, list[dict]] = defaultdict(list)
    n_files = n_cand = n_long = n_bad = 0
    for path, text in sorted(files.items()):
        repo = next(r for r in repos if path.startswith(r + "/"))
        if _is_test(path[len(repo) + 1:]):
            continue
        n_files += 1
        for c in candidates(path, text, taken.get(path, [])):
            n_cand += 1
            if count(prefill_text(c["context"])) > 28_000:
                n_long += 1
                continue
            c["group"] = repo
            it = ReasonItem(id=c["id"], context=c["context"], question=c["question"], answer=None, meta={})
            c["text"] = deveval_gold_text(it, c["body"]) + "<|im_end|>"
            if not gold_ok(c):  # gate (b) per item: the scorer's extractor must recover the body
                n_bad += 1
                continue
            per_repo[repo].append(c)
    for repo in per_repo:
        per_repo[repo].sort(key=lambda c: hashlib.sha256(f"aug1015|{c['id']}".encode()).hexdigest())
    chosen: list[dict] = []
    k = 0
    while len(chosen) < a.cap and any(len(v) > k for v in per_repo.values()):
        for repo in repos:
            if len(per_repo.get(repo, [])) > k and len(chosen) < a.cap:
                chosen.append(per_repo[repo][k])
        k += 1
    random.Random(0).shuffle(chosen)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bad = 0
    with out.open("w") as f:
        f.write(json.dumps({"kind": "deveval_aug", "cap": a.cap, "repos": repos, "n_files": n_files,
                            "n_candidates": n_cand, "n_too_long": n_long, "n_extractor_fail": n_bad,
                            "per_repo_available": {r: len(v) for r, v in per_repo.items()}}) + "\n")
        for c in chosen:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"[deveval_aug] {n_files} source files, {n_cand} candidates ({n_long} too long, {n_bad} extractor fails), chosen {len(chosen)} "
          f"over {len(per_repo)} repos (round robin, max per repo {max(sum(c['group'] == r for c in chosen) for r in repos)})"
          f" -> {out}", flush=True)
    return 1 if bad else 0


def _stmts(src: str) -> list[str] | None:
    from .gen_deveval import _parse_body

    b = _parse_body(src)
    if b is None:
        return None
    return [ast.dump(x) for x in b if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)
                                           and isinstance(x.value.value, str))]


def gold_ok(c: dict) -> bool:
    from .gen_deveval import extract_body
    from .reason import final_part

    kind, body = extract_body(final_part(c["text"]), c["name"])
    got = _stmts(body)
    return kind == "ok" and got is not None and got == _stmts(c["body"])


def check_gold(a: argparse.Namespace) -> int:
    """Gate (b): every synthetic gold through the scorer's extractor: kind 'ok' and the extracted body has the AST of
    the real body (docstring excluded)."""
    from .gen_deveval import _parse_body, extract_body
    from .reason import final_part

    def stmts(src: str) -> list[str] | None:
        b = _parse_body(src)
        if b is None:
            return None
        b = [x for x in b if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)
                                  and isinstance(x.value.value, str))]
        return [ast.dump(x) for x in b]

    bad, n = [], 0
    for line in Path(a.items).read_text().splitlines()[1:]:
        c = json.loads(line)
        n += 1
        kind, body = extract_body(final_part(c["text"]), c["name"])
        if kind != "ok" or stmts(body) is None or stmts(body) != stmts(c["body"]):
            bad.append((c["id"], kind))
    print(f"[deveval_aug] check-gold: {n} items, {len(bad)} mismatches: {bad[:10]}")
    return 1 if bad else 0


def load_aug(path: str) -> tuple[list[Any], dict[str, dict]]:
    """(ReasonItems, target rows) of a synthetic item file (kvt.sft_small train --aug)."""
    from .reason import ReasonItem

    items, rows = [], {}
    for line in Path(path).read_text().splitlines()[1:]:
        c = json.loads(line)
        items.append(ReasonItem(id=c["id"], context=c["context"], question=c["question"], answer=None,
                                meta={"group": c["group"], "doc_id": c["id"]}))
        rows[c["id"]] = {"id": c["id"], "text": c["text"], "finished": True, "looped": False}
    return items, rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.deveval_aug")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    b = sub.add_parser("build")
    b.add_argument("--cap", type=int, default=3632)
    b.add_argument("--out", required=True)
    g = sub.add_parser("check-gold")
    g.add_argument("items")
    a = ap.parse_args(argv)
    return {"check": check, "build": build, "check-gold": check_gold}[a.cmd](a)


if __name__ == "__main__":
    import importlib

    sys.exit(importlib.import_module("kvt.deveval_aug").main())
