"""Shared AST helpers for the guard tests: every ``kvt/**/*.py`` parsed once, with docstrings told apart from code.

The gates read CODE only: string literals that are not docstrings, identifiers and module/class-level assignments.
Comments and docstrings may name models, markers or env vars freely, because they describe; code may not, because it
branches or builds data. Paths are repo-relative POSIX strings (``kvt/models/chat.py``).
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KVT = REPO / "kvt"


@dataclass(frozen=True)
class Source:
    rel: str            # repo-relative, e.g. "kvt/engine/padded.py"
    text: str
    tree: ast.Module

    def under(self, *prefixes: str) -> bool:
        """True when the file is one of / inside one of ``prefixes`` (``"kvt/models/"`` or ``"kvt/paths.py"``)."""
        return any(self.rel == p or (p.endswith("/") and self.rel.startswith(p)) for p in prefixes)


@cache
def sources() -> tuple[Source, ...]:
    """Every Python file of the package, parsed (sorted by path)."""
    out = []
    for p in sorted(KVT.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8")
        out.append(Source(p.relative_to(REPO).as_posix(), text, ast.parse(text, filename=str(p))))
    return tuple(out)


def _docstring_ids(tree: ast.Module) -> frozenset[int]:
    """ids of the docstring nodes: the first string statement of a module / class / function, and the attribute
    docstring convention (a bare string statement right after an assignment)."""
    out: set[int] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for i, stmt in enumerate(body):
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)):
                continue
            first = i == 0 and isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            after_assign = i > 0 and isinstance(body[i - 1], ast.Assign | ast.AnnAssign)
            if first or after_assign:
                out.add(id(stmt.value))
    return frozenset(out)


def code_strings(src: Source) -> Iterator[tuple[int, str]]:
    """(line, text) of every string literal that is not a docstring (f-string pieces included)."""
    docs = _docstring_ids(src.tree)
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            yield node.lineno, node.value


def identifiers(src: Source) -> Iterator[tuple[int, str]]:
    """(line, name) of every identifier the code defines or uses: names, attributes, defs, classes, arguments,
    keyword arguments and imported names / modules."""
    for node in ast.walk(src.tree):
        if isinstance(node, ast.Name):
            yield node.lineno, node.id
        elif isinstance(node, ast.Attribute):
            yield node.lineno, node.attr
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield node.lineno, node.name
        elif isinstance(node, ast.arg):
            yield node.lineno, node.arg
        elif isinstance(node, ast.keyword) and node.arg is not None:
            yield node.value.lineno, node.arg
        elif isinstance(node, ast.alias):
            yield node.lineno, node.asname or node.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


def module_statements(body: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements that run at import time: the body plus the branches of module-level ``if`` / ``try`` / ``with``."""
    for stmt in body:
        if isinstance(stmt, ast.If):
            yield from module_statements(stmt.body)
            yield from module_statements(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from module_statements(stmt.body)
            for h in stmt.handlers:
                yield from module_statements(h.body)
            yield from module_statements(stmt.orelse)
            yield from module_statements(stmt.finalbody)
        elif isinstance(stmt, ast.With):
            yield from module_statements(stmt.body)
        else:
            yield stmt


def report(title: str, hits: Iterable[str], hint: str) -> str:
    """One failure message listing every violation (so a single run shows all of them)."""
    lines = sorted(set(hits))
    return f"{title}: {len(lines)} violation(s)\n  " + "\n  ".join(lines) + f"\n{hint}"
