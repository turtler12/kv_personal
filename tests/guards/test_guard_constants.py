"""DECISIONS #33: no hidden numeric constants in ``kvt/``.

A numeric constant is a module-level assignment whose value contains a number literal (``X = 64``, ``A, B = 4, 256``,
``T = {"k": 1e-5}``, ``C = Cfg(kl=1.0)``), or a class attribute that is UPPER_CASE with a number in it, or any class
attribute / dataclass field defaulting to a number other than 0, 1 or -1 (so moving a constant into a class body does
not hide it). Enum members are not constants. Numbers used as subscripts (``sha[:16]``) do not count. Bools are not
numbers. Each one must be listed in ``constants_allowlist.py``; the allowlist may not keep entries that are gone.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator

import pytest

from tests.guards._scan import Source, module_statements, report, sources
from tests.guards.constants_allowlist import ALLOWED

_UPPER = re.compile(r"_?[A-Z][A-Z0-9_]*$")
_ENUM_BASES = frozenset({"Enum", "IntEnum", "Flag", "IntFlag", "StrEnum"})
_TRIVIAL = frozenset({0, 1, -1})
_HINT = ("Each is a hidden constant (DECISIONS #33). Make it a config field (hashed, no default, set in the presets), "
         "a pin provenance field, or a [speed] knob; only a true constant / numerics-only / ops value may stay, listed "
         "in tests/guards/constants_allowlist.py with its category and reason (see hidden_constants.md section 2).")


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


def _found() -> dict[str, int]:
    return {key: line for src in sources() for key, line in numeric_constants(src)}


def test_no_hidden_numeric_constants() -> None:
    found = _found()
    hits = [f"{key.replace('::', f':{line}: ')}" for key, line in found.items() if key not in ALLOWED]
    if hits:
        pytest.fail(report("numeric constants outside the allowlist", hits, _HINT), pytrace=False)


def test_allowlist_has_no_stale_entries() -> None:
    found = _found()
    stale = [key for key in ALLOWED if key not in found]
    if stale:
        pytest.fail(report("allowlist entries that are no longer numeric constants in kvt/", stale,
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
