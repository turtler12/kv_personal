"""DocMath-Eval scorer: the first number of the reply's last "the answer is ..." line (else of its last ``\\boxed{}``;
in place of the official gpt-3.5 extractor), then the official ``normalize`` (a safe arithmetic evaluator in place of
``eval``) and ``compare_two_numbers`` of ``yale-nlp/DocMath-Eval`` ``utils/evaluation_utils.py``. Pure Python."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

from kvt.evals.base import BenchItem, ResultRow, ScoreRow
from kvt.scoring.base import SCORERS, register_scorer, score_file_name
from kvt.scoring.common import Reply, gen_outcome, score_row

NAME = "docmath"
VERSION = SCORERS[NAME].version
_ANSWER = re.compile(r"the answer is[:\s]*([^\n]*)", re.I)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_NUMBER = re.compile(r"[-+]?\$?\s*(?:\d[\d,]*)?\.?\d+(?:\s*%)?")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def harness_lock(harness: Path | None) -> None:
    return None


def extract(text: str) -> str | None:
    """The answer string: the first number of the last "the answer is" line, else of the last ``\\boxed{}``."""
    for found in (_ANSWER.findall(text), _BOXED.findall(text)):
        for cand in reversed(found):
            m = _NUMBER.search(cand.replace("*", ""))
            if m:
                return m.group(0)
    return None


def _arith(node: ast.AST) -> float:
    """A number / + - * / ** / ``math.pow`` expression; anything else raises."""
    if isinstance(node, ast.Expression):
        return _arith(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_arith(node.left), _arith(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_arith(node.operand))
    if (isinstance(node, ast.Call) and ast.unparse(node.func) == "math.pow" and len(node.args) == 2
            and not node.keywords):
        return math.pow(_arith(node.args[0]), _arith(node.args[1]))
    raise ValueError(ast.dump(node))


def _is_number(s: str) -> bool:
    return bool(re.match(r"^[-+]?(\d{1,3}(,\d{3})*|(\d+))(\.\d+)?$", s))


def normalize(prediction: str) -> float | None:
    """The official ``normalize`` of a numeric answer: a number, None for a list / option / text answer (scored
    wrong), 0.0 when it does not evaluate (as the official ``eval`` fallback)."""
    p = prediction.strip().rstrip(".")
    for money in ["£", "€", "¥", "million", "billion", "thousand", "US", "USD", "RMB"]:
        p = p.replace(money, "")
    for sep in ("=", "≈"):
        if sep in p:
            p = p.split(sep)[-1].strip()
    for ch in ("`", "%", "$", "°"):
        p = p.replace(ch, "")
    if "approximately" in p:
        p = p.replace("approximately", "").strip()
    if " or " in p:
        p = p.split(" or ")[0]
    if re.match(r"[-+]?(?:[\d,]*\.*\d+) [^0-9 ]+$", p):
        p = re.search(r"([-+]?(?:[\d,]*\.*\d+)) [^0-9 ]+$", p).group(1)  # type: ignore[union-attr]
    if re.match(r"[^0-9 ]+ [-+]?(?:[\d,]*\.*\d+)$", p):
        p = re.search(r"[^0-9 ]+ ([-+]?(?:[\d,]*\.*\d+))$", p).group(1)  # type: ignore[union-attr]
    if re.match(r"[-+]?(?:[\d,]*\.*\d+)[^\d]{1,2}$", p):
        p = re.search(r"([-+]?(?:[\d,]*\.*\d+))[^\d]{1,2}$", p).group(1)  # type: ignore[union-attr]
    if re.match(r"[^-+\d]{1,2}(?:[\d,]*\.*\d+)$", p):
        p = re.search(r"[^-+\d]{1,2}((?:[\d,]*\.*\d+))$", p).group(1)  # type: ignore[union-attr]
    if "10^" in p:
        p = re.sub(r"10\^(-?\d+)", r"math.pow(10, \1)", p)
    p = p.replace(" x ", "*").replace(" × ", "*")
    if _is_number(p):
        p = p.replace(",", "")
    if re.search(r"\([a-d]\)", p) or "True" in p or "False" in p:
        return None
    p = p or "0"
    try:
        tree = ast.parse(p, mode="eval")
    except SyntaxError:
        return 0.0
    if isinstance(tree.body, (ast.Tuple, ast.List, ast.Set)):
        return None
    try:
        return _arith(tree)
    except (ValueError, ArithmeticError, OverflowError):
        return 0.0


def _within_eps(pred: float, gt: float) -> bool:
    eps = abs(gt) * 0.0015
    return gt - eps <= pred <= gt + eps


def _round_up(x: float, decimals: int) -> float:
    f = 10**decimals
    return math.ceil(x * f) / f


def compare_two_numbers(p: float, gt: float) -> bool:
    """The official comparison: a power-of-ten scale, x100 / x1000 / x100000 scale, 3-decimal round-up, 0.15%."""
    v1, v2 = max(abs(gt), abs(p)), min(abs(gt), abs(p))
    if v1 != 0 and v2 != 0 and int(math.log10(v1 / v2)) == math.log10(v1 / v2):
        return True
    if (v2 <= v1 / 50 and _within_eps(v2 * 100, v1)) or (v2 <= v1 / 500 and _within_eps(v2 * 1000, v1)) \
            or (v2 <= v1 / 50000 and _within_eps(v2 * 100000, v1)):
        return True
    if _round_up(v1, 3) == _round_up(v2, 3):
        return True
    return _within_eps(p, gt)


def docmath_correct(text: str, gold: float) -> tuple[str | None, bool]:
    """(extracted answer, correct) of one reply."""
    ans = extract(text)
    if ans is None:
        return None, False
    pred = normalize(ans)
    return ans, pred is not None and compare_two_numbers(pred, gold)


@register_scorer(NAME)
def score(rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
          reply: Reply) -> Iterator[ScoreRow]:
    name = score_file_name(NAME)
    for r in rows:
        item = items[r.id]
        kind = gen_outcome(r)
        text = reply.text(r) if kind is None else None
        ans, ok = docmath_correct(text, float(item.gold)) if text is not None else (None, False)
        oc = kind or ("unparseable" if ans is None else "correct" if ok else "wrong")
        yield score_row(r, name, correct=ok, score=float(ok), harness_lock=None,
                        detail={"pred": ans, "outcome": oc, "bucket": item.meta.get("bucket")})
