"""SPEC 2: no hidden data- or result-changing constants in ``kvt/`` code (numbers and string rules).

A numeric constant is a module-level assignment whose value contains a number literal (``X = 64``, ``A, B = 4, 256``,
``T = {"k": 1e-5}``, ``C = Cfg(kl=1.0)``), or a class attribute that is UPPER_CASE with a number in it, or any class
attribute / dataclass field defaulting to a number other than 0, 1 or -1 (so moving a constant into a class body does
not hide it). Enum members are not constants. Numbers used as subscripts (``sha[:16]``) do not count. Bools are not
numbers.

String rules (outside ``kvt/models/``, where ChatFormat owns prompt markup, and ``kvt/migrate/``, which reads legacy
formats): a literal salt / namespace (a string literal argument of a seed / hash call, or of a ``salt=`` /
``namespace=`` keyword), a literal prompt joiner (a whitespace-only literal with two or more newlines), and a
module/class string constant named like a rule (``*_SALT``, ``*_PROMPT``, ``*_TEMPLATE``, ...).

Each hit must be listed in ``constants_allowlist.py``; the allowlist may not keep entries that are gone.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

import pytest

from tests.guards._scan import Source, code_strings, module_statements, report, sources
from tests.guards.constants_allowlist import ALLOWED

_UPPER = re.compile(r"_?[A-Z][A-Z0-9_]*$")
_ENUM_BASES = frozenset({"Enum", "IntEnum", "Flag", "IntFlag", "StrEnum"})
_TRIVIAL = frozenset({0, 1, -1})
_HINT = ("Each is a hidden constant (SPEC 2). Make it a config field (configs/globals.toml for shared rules), a pin "
         "provenance field, or a [speed] knob; only a true constant / numerics-only / ops value may stay, listed in "
         "tests/guards/constants_allowlist.py with its category and reason.")
STRING_EXEMPT = ("kvt/models/", "kvt/migrate/")
_HASH_FN = re.compile(r"seed|sha\d*$|hash|digest|salt|^Random$", re.IGNORECASE)
_SALT_KW = frozenset({"salt", "namespace"})
_RULE_NAME = re.compile(r"SALT|NAMESPACE|TEMPLATE|PROMPT|JOINER|INSTRUCTION|FALLBACK|(^|_)(SEP|HEAD)$")


def _is_number(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and type(node.value) in (int, float, complex)


def _has_number(expr: ast.AST) -> bool:
    """A number literal anywhere in ``expr``, except inside subscript slices / indices."""
    if _is_number(expr):
        return True
    for name, child in ast.iter_fields(expr):
        if isinstance(expr, ast.Subscript) and name == "slice":
            continue
        kids = child if isinstance(child, list) else [child]
        if any(isinstance(k, ast.AST) and _has_number(k) for k in kids):
            return True
    return False


def _bare_number(expr: ast.AST) -> float | complex | None:
    """The value of ``n``, ``-n`` or ``field(default=n)``; None for anything else."""
    if isinstance(expr, ast.Call) and getattr(expr.func, "id", getattr(expr.func, "attr", None)) == "field":
        expr = next((k.value for k in expr.keywords if k.arg == "default"), expr)
    sign = 1
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub | ast.UAdd):
        sign = -1 if isinstance(expr.op, ast.USub) else 1
        expr = expr.operand
    return sign * expr.value if _is_number(expr) else None   # type: ignore[attr-defined]


def _targets(stmt: ast.stmt) -> list[tuple[str, ast.expr]]:
    """(name, value) pairs of an assignment; ``A, B = 1, "x"`` pairs element-wise."""
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
        return [(stmt.target.id, stmt.value)]
    if not isinstance(stmt, ast.Assign):
        return []
    out: list[tuple[str, ast.expr]] = []
    for t in stmt.targets:
        if (isinstance(t, ast.Tuple) and isinstance(stmt.value, ast.Tuple) and len(t.elts) == len(stmt.value.elts)
                and all(isinstance(e, ast.Name) for e in t.elts)):
            out += [(e.id, v) for e, v in zip(t.elts, stmt.value.elts, strict=True)]   # type: ignore[attr-defined]
        else:
            out += [(n.id, stmt.value) for n in ast.walk(t) if isinstance(n, ast.Name)]
    return out


def _is_enum(cls: ast.ClassDef) -> bool:
    return any(getattr(b, "id", getattr(b, "attr", None)) in _ENUM_BASES for b in cls.bases)


def numeric_constants(src: Source) -> Iterator[tuple[str, int]]:
    """(allowlist key, line) of every numeric constant of one file."""
    for stmt in module_statements(src.tree.body):
        for name, value in _targets(stmt):
            if _has_number(value):
                yield f"{src.rel}::{name}", stmt.lineno
        if isinstance(stmt, ast.ClassDef) and not _is_enum(stmt):
            for inner in stmt.body:
                for name, value in _targets(inner):
                    bare = _bare_number(value)
                    if (_UPPER.match(name) and _has_number(value)) or (bare is not None and bare not in _TRIVIAL):
                        yield f"{src.rel}::{stmt.name}.{name}", inner.lineno


def _literals(expr: ast.AST) -> Iterator[str]:
    """String literals inside ``expr`` that could be a salt: not subscript keys (``r["id"]``), not ``encode`` args."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        yield expr.value
    elif isinstance(expr, ast.Subscript):
        yield from _literals(expr.value)
    elif isinstance(expr, ast.Call) and getattr(expr.func, "attr", None) in ("encode", "decode"):
        yield from _literals(expr.func)
    else:
        for child in ast.iter_child_nodes(expr):
            yield from _literals(child)


def string_rules(src: Source) -> Iterator[tuple[str, int]]:
    """(allowlist key, line) of every literal salt / namespace, prompt joiner and rule-named string constant."""
    if src.under(*STRING_EXEMPT):
        return
    for node in ast.walk(src.tree):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "attr", getattr(node.func, "id", "")) or ""
        args = [*node.args, *(k.value for k in node.keywords)] if _HASH_FN.search(name) else []
        args += [k.value for k in node.keywords if k.arg in _SALT_KW]
        for a in args:
            for text in _literals(a):
                if re.search(r"[A-Za-z0-9]", text):
                    yield f"{src.rel}::salt {text!r}", node.lineno
    for line, text in code_strings(src):
        if not text.strip() and text.count("\n") >= 2:
            yield f"{src.rel}::joiner {text!r}", line
    stmts = list(module_statements(src.tree.body))
    stmts += [s for c in stmts if isinstance(c, ast.ClassDef) for s in c.body]
    for stmt in stmts:
        for name, value in _targets(stmt):
            if _RULE_NAME.search(name) and isinstance(value, ast.Constant | ast.JoinedStr) and \
                    not isinstance(getattr(value, "value", ""), int | float):
                yield f"{src.rel}::{name}", stmt.lineno


def _found() -> dict[str, int]:
    return {key: line for src in sources() for scan in (numeric_constants, string_rules) for key, line in scan(src)}


def test_no_hidden_constants() -> None:
    found = _found()
    hits = [f"{key.replace('::', f':{line}: ')}" for key, line in found.items() if key not in ALLOWED]
    if hits:
        pytest.fail(report("hidden constants outside the allowlist", hits, _HINT), pytrace=False)


def test_allowlist_has_no_stale_entries() -> None:
    found = _found()
    stale = [key for key in ALLOWED if key not in found]
    if stale:
        pytest.fail(report("allowlist entries that are no longer constants in kvt/", stale,
                           "Delete them from tests/guards/constants_allowlist.py (or fix the key after a rename)."),
                    pytrace=False)


def test_allowlist_entries_are_explained() -> None:
    bad = [k for k, (cat, why) in ALLOWED.items()
           if cat not in ("definition", "numerics", "ops", "check", "style", "speed") or len(why.strip()) < 4
           or "::" not in k or not k.startswith("kvt/")]
    if bad:
        pytest.fail(report("malformed allowlist entries", bad, "Key = '<kvt/path.py>::<NAME>', a category, a reason."),
                    pytrace=False)


def test_detector_examples() -> None:
    """The detector itself, on a synthetic module (so a refactor of the scan cannot silently disable the gate)."""
    text = '''
import enum
from dataclasses import dataclass, field
A = 64
B, C = 4, "x"
D = {"k": 1e-5}
E = Cfg(kl=1.0)
F = "s"[:16]
G = True
H = -3
if X:
    I = 2 ** 30
class K:
    LIMIT = 8
    small: int = 1
    big: int = 4096
    fld: int = field(default=28_000)
    name = "x"
class L(enum.Flag):
    NONE = 0
def f():
    M = 5
'''
    src = Source("kvt/x.py", text, ast.parse(text))
    got = sorted(k.split("::")[1] for k, _ in numeric_constants(src))
    assert got == ["A", "B", "D", "E", "H", "I", "K.LIMIT", "K.big", "K.fld"]


def test_string_rule_detector_examples() -> None:
    text = '''
ORDER_SALT = "v1"
NAME = "x"
a = salted_sha("qmsum-v1", r["id"])
b = hashlib.sha256(x.encode("utf-8"))
c = item_seed(0, rid, salt="eval")
d = ctx + "\\n\\n"
e = Random(f"{salt}|{seed}")
f = pick(rows, namespace="ns-v1")
'''
    src = Source("kvt/x.py", text, ast.parse(text))
    got = sorted({k.split("::")[1] for k, _ in string_rules(src)})
    assert got == ["ORDER_SALT", "joiner '\\n\\n'", "salt 'eval'", "salt 'ns-v1'", "salt 'qmsum-v1'"]
