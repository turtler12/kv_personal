"""Reasoning benchmarks for kvt/reason.py (each registers a ReasonBench).

``vartrack`` is a SYNTHETIC sanity benchmark (no download): a context of chained integer assignments among
distractor variables and a question for one variable whose value needs every link of its chain (multi-step
arithmetic). Deterministic from the item index; answers are exact integers. It checks the engine end to end
(thinking on, answer extraction, transfer arm) before the real benchmarks.
"""

from __future__ import annotations

import random

from .reason import ReasonBench, ReasonItem, answer_line, boxed, last_number, register


def _vartrack_items(n: int = 500, depth: int = 6, distractors: int = 30) -> list[ReasonItem]:
    items = []
    for i in range(n):
        rng = random.Random(f"vartrack-{i}")
        names = rng.sample([f"{a}{b}" for a in "abcdefghjkmnpqrstuvwxyz" for b in "abcdefghjkmnpqrstuvwxyz"],
                           depth + distractors)
        chain, others = names[:depth], names[depth:]
        lines, val = [], {}
        v0 = rng.randint(2, 20)
        lines.append((chain[0], f"{chain[0]} = {v0}"))
        val[chain[0]] = v0
        for j in range(1, depth):
            op, c = rng.choice(["+", "-", "*"]), rng.randint(2, 9)
            val[chain[j]] = {"+": val[chain[j - 1]] + c, "-": val[chain[j - 1]] - c, "*": val[chain[j - 1]] * c}[op]
            lines.append((chain[j], f"{chain[j]} = {chain[j - 1]} {op} {c}"))
        for o in others:
            src = rng.choice(list(val))
            op, c = rng.choice(["+", "-", "*"]), rng.randint(2, 9)
            val[o] = {"+": val[src] + c, "-": val[src] - c, "*": val[src] * c}[op]
            lines.append((o, f"{o} = {src} {op} {c}"))
        # keep definition order valid (a variable is defined before use): chain order, distractors after their source
        ctx = "Variable definitions:\n" + "\n".join(s for _, s in lines)
        q = (f"What is the value of {chain[-1]}? Reason step by step, then give the final integer as "
             f"\\boxed{{N}}.")
        items.append(ReasonItem(id=f"vt{i}", context=ctx, question=q, answer=val[chain[-1]]))
    return items


def _int_extract(text: str):
    s = boxed(text) or answer_line(text)
    x = last_number(s) if s is not None else last_number(text[-200:])
    return None if x is None else x


register(ReasonBench(
    name="vartrack", load=_vartrack_items, extract=_int_extract,
    check=lambda pred, it: pred is not None and abs(pred - it.answer) < 1e-6, max_new=4096,
    note="synthetic sanity check: chained integer assignments (depth 6) among 30 distractors",
))
