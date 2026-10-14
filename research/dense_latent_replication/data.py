"""Pure data contracts for the Dense Latent Communication replication.

The functions in this module deliberately have no Hugging Face dependency so
dataset rows and answer extraction can be unit tested without network access.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
import re
import signal
import threading
from typing import Any, Mapping, Sequence


_SPACE_RE = re.compile(r"\s+")
_ANSWER_HEADER_RE = re.compile(r"^(?:Final\s+)?Answer\s*:\s*(.*)$", re.IGNORECASE)
_TERMINAL_NUMBER_RE = re.compile(
    r"^\s*(?:final(?:\s+answer|\s+result)?\s*(?:is|=|:)?\s*)?"
    r"([-+]?\$?[\d,]+(?:\.\d+)?(?:\s*/\s*[-+]?\d+(?:\.\d+)?)?%?)"
    r"\s*[.!]?\s*$",
    re.IGNORECASE,
)
SYMBOLIC_EQUIVALENCE_POLICY = (
    "restricted arithmetic grammar: numbers, named symbols, pi, + - * /, integer or "
    "rational powers, parentheses, and LaTeX frac/sqrt; 256 characters, 128 AST nodes, "
    "250ms simplify timeout; no implicit multiplication or general LaTeX parsing"
)
_MAX_SYMBOLIC_LENGTH = 256
_MAX_AST_NODES = 128
_MAX_INTEGER_DIGITS = 32
_SIMPLIFY_TIMEOUT_SECONDS = 0.25
_MATH_TASKS = {"gsm8k", "math_algebra", "math500"}
_MULTIPLE_CHOICE_TASKS = {"arc_challenge", "openbookqa", "mmlu_redux", "medqa"}


class _SymbolicTimeout(Exception):
    pass


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_question(value: str) -> str:
    """Normalize exact-question identities without semantic rewriting."""
    if not isinstance(value, str):
        raise TypeError("question must be a string")
    return _SPACE_RE.sub(" ", value).strip().casefold()


def stable_row_id(
    task: str, source_repo: str, source_revision: str, source_split: str, source_id: Any
) -> str:
    identity = canonical_json(
        [task, source_repo, source_revision, source_split, str(source_id)]
    )
    return f"{task}:{sha256_text(identity)[:24]}"


def normalize_arc_answer(answer_key: Any, labels: Sequence[str]) -> str:
    normalized_labels = [str(label).strip().upper() for label in labels]
    orders = []
    for index, label in enumerate(normalized_labels):
        if label.isdigit():
            orders.append(int(label) - 1)
        elif len(label) == 1 and label.isalpha():
            orders.append(ord(label) - ord("A"))
        else:
            orders.append(index)
    if len(set(orders)) != len(orders):
        raise ValueError(f"ARC labels do not define distinct choices: {labels!r}")
    value = str(answer_key).strip().upper()
    if value in normalized_labels:
        target_order = orders[normalized_labels.index(value)]
        return chr(ord("A") + sorted(orders).index(target_order))
    if value.isdigit() and 1 <= int(value) <= len(normalized_labels):
        return chr(ord("A") + int(value) - 1)
    raise ValueError(f"ARC answer key {answer_key!r} is absent from {labels!r}")


def canonicalize_arc_question(row: Mapping[str, Any]) -> tuple[str, str]:
    question = str(row.get("question", "")).strip()
    choices = row.get("choices")
    if not question or not isinstance(choices, Mapping):
        raise ValueError("ARC row requires a question and choices mapping")
    labels = choices.get("label")
    texts = choices.get("text")
    if not isinstance(labels, Sequence) or isinstance(labels, str):
        raise ValueError("ARC choice labels must be a sequence")
    if not isinstance(texts, Sequence) or isinstance(texts, str):
        raise ValueError("ARC choice texts must be a sequence")
    if not labels or len(labels) != len(texts):
        raise ValueError("ARC choices must have matching non-empty labels and texts")
    indexed: list[tuple[int, str]] = []
    for index, (label, text) in enumerate(zip(labels, texts, strict=True)):
        raw_label = str(label).strip().upper()
        if raw_label.isdigit():
            order = int(raw_label) - 1
        elif len(raw_label) == 1 and raw_label.isalpha():
            order = ord(raw_label) - ord("A")
        else:
            order = index
        indexed.append((order, str(text).strip()))
    if len({order for order, _ in indexed}) != len(indexed):
        raise ValueError("ARC choice labels do not define a unique order")
    indexed.sort(key=lambda item: item[0])
    canonical_labels = [chr(ord("A") + index) for index in range(len(indexed))]
    prompt = question + "\n" + "\n".join(
        f"{label}. {text}"
        for label, (_, text) in zip(canonical_labels, indexed, strict=True)
    )
    gold = normalize_arc_answer(row.get("answerKey"), [str(label) for label in labels])
    return prompt, gold


def extract_final_answer(text: str) -> str | None:
    """Extract a declared final answer without scanning intermediate reasoning."""
    if not isinstance(text, str):
        return None
    lines = text.splitlines()
    marked: list[str] = []
    for index, line in enumerate(lines):
        normalized = _strip_markdown_line(line)
        match = _ANSWER_HEADER_RE.fullmatch(normalized)
        if match is None:
            continue
        answer = _strip_markdown_line(match.group(1))
        if not answer:
            answer = next(
                (
                    _strip_markdown_line(candidate)
                    for candidate in lines[index + 1 :]
                    if _strip_markdown_line(candidate)
                ),
                "",
            )
        if answer:
            marked.append(answer)
    if marked:
        return _clean_answer(marked[-1])
    boxed = _boxed_values(text)
    if boxed:
        return _clean_answer(boxed[-1])
    nonempty_lines = [line.strip() for line in lines if line.strip()]
    if not nonempty_lines:
        return None
    match = _TERMINAL_NUMBER_RE.fullmatch(nonempty_lines[-1])
    return _clean_answer(match.group(1)) if match else None


def _strip_markdown_line(value: str) -> str:
    value = re.sub(r"^#{1,6}\s*", "", value.strip())
    for marker in ("***", "___", "**", "__", "*", "_"):
        if value.startswith(marker) and value.endswith(marker) and len(value) > 2 * len(marker):
            value = value[len(marker) : -len(marker)].strip()
            break
    return value


def _boxed_values(text: str) -> list[str]:
    """Return braced or scalar ``\\boxed`` values from canonical MATH solutions."""
    values: list[str] = []
    cursor = 0
    while True:
        start = text.find(r"\boxed", cursor)
        if start < 0:
            return values
        brace = start + len(r"\boxed")
        while brace < len(text) and text[brace].isspace():
            brace += 1
        if brace >= len(text):
            return values
        if text[brace] != "{":
            # Two official MATH algebra rows use ``\boxed 2`` / ``\boxed 9``.
            # Accept one unbraced scalar token, stopping before TeX/prose syntax.
            end = brace
            while end < len(text) and not text[end].isspace() and text[end] not in "$.,;":
                end += 1
            if end > brace:
                values.append(text[brace:end])
            cursor = max(end, brace + 1)
            continue
        depth = 1
        end = brace + 1
        while end < len(text) and depth:
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
            end += 1
        if depth == 0:
            values.append(text[brace + 1 : end - 1])
        cursor = max(end, brace + 1)


def _clean_answer(value: str) -> str:
    value = value.strip().strip("`*")
    boxed = _boxed_values(value)
    if boxed:
        value = boxed[-1].strip()
    # Explicit answers may include a short label followed by punctuation.
    choice = re.fullmatch(r"\(?\s*([A-Za-z])\s*\)?[.]?", value)
    if choice:
        return choice.group(1)
    return value.rstrip(". ")


def _numeric(value: str) -> Fraction | None:
    compact = value.strip().replace("$", "").replace(",", "").replace(" ", "")
    compact = compact.replace(r"\,", "")
    while len(compact) >= 2 and compact[0] == "{" and compact[-1] == "}":
        compact = compact[1:-1]
    percent = compact.endswith("%")
    if percent:
        compact = compact[:-1]
    latex_fraction = re.fullmatch(
        r"(?P<sign>[+-]?)\\(?:[dt]?frac)\{(?P<numerator>[+-]?\d+(?:\.\d+)?)\}"
        r"\{(?P<denominator>[+-]?\d+(?:\.\d+)?)\}",
        compact,
    )
    try:
        if latex_fraction:
            number = (
                Fraction(latex_fraction.group("numerator"))
                / Fraction(latex_fraction.group("denominator"))
            )
            if latex_fraction.group("sign") == "-":
                number = -number
        else:
            number = Fraction(compact)
    except (ValueError, ZeroDivisionError):
        return None
    return number / 100 if percent else number


def _braced_group(text: str, start: int) -> tuple[str, int] | None:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        return None
    depth = 1
    cursor = start + 1
    while cursor < len(text) and depth:
        if text[cursor] == "{":
            depth += 1
        elif text[cursor] == "}":
            depth -= 1
        cursor += 1
    if depth:
        return None
    return text[start + 1 : cursor - 1], cursor


def _restricted_latex_to_expression(value: str) -> str | None:
    if len(value) > _MAX_SYMBOLIC_LENGTH:
        return None
    text = value.strip().strip("$").replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\,", "").replace(r"\!", "")
    output: list[str] = []
    cursor = 0
    while cursor < len(text):
        command = next(
            (
                candidate
                for candidate in (r"\dfrac", r"\tfrac", r"\frac")
                if text.startswith(candidate, cursor)
            ),
            None,
        )
        if command:
            numerator = _braced_group(text, cursor + len(command))
            if numerator is None:
                return None
            denominator = _braced_group(text, numerator[1])
            if denominator is None:
                return None
            left = _restricted_latex_to_expression(numerator[0])
            right = _restricted_latex_to_expression(denominator[0])
            if left is None or right is None:
                return None
            output.append(f"(({left})/({right}))")
            cursor = denominator[1]
            continue
        if text.startswith(r"\sqrt", cursor):
            radicand = _braced_group(text, cursor + len(r"\sqrt"))
            if radicand is None:
                return None
            expanded = _restricted_latex_to_expression(radicand[0])
            if expanded is None:
                return None
            output.append(f"sqrt({expanded})")
            cursor = radicand[1]
            continue
        if text.startswith(r"\pi", cursor):
            output.append("pi")
            cursor += len(r"\pi")
            continue
        if text.startswith(r"\cdot", cursor):
            output.append("*")
            cursor += len(r"\cdot")
            continue
        if text.startswith(r"\times", cursor):
            output.append("*")
            cursor += len(r"\times")
            continue
        if text[cursor] == "\\":
            return None
        if text[cursor] == "^":
            exponent = _braced_group(text, cursor + 1)
            if exponent is not None:
                expanded = _restricted_latex_to_expression(exponent[0])
                if expanded is None:
                    return None
                output.append(f"**({expanded})")
                cursor = exponent[1]
                continue
            output.append("**")
            cursor += 1
            continue
        if text[cursor] in "{}[];=\"'":
            return None
        output.append(text[cursor])
        cursor += 1
    expression = "".join(output).strip()
    return expression if expression and len(expression) <= _MAX_SYMBOLIC_LENGTH * 4 else None


def _build_sympy(node: ast.AST, sympy: Any) -> Any:
    if isinstance(node, ast.Expression):
        return _build_sympy(node.body, sympy)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError("booleans are not math answers")
        literal = repr(node.value)
        if len(literal.replace(".", "").lstrip("-")) > _MAX_INTEGER_DIGITS:
            raise ValueError("numeric literal is too large")
        return sympy.Rational(literal)
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return sympy.pi
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,15}", node.id):
            raise ValueError("symbol name is outside the restricted grammar")
        return sympy.Symbol(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _build_sympy(node.operand, sympy)
        return operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.BinOp):
        left, right = _build_sympy(node.left, sympy), _build_sympy(node.right, sympy)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.Pow):
            if right.is_Integer and abs(int(right)) > 100:
                raise ValueError("integer exponent is too large")
            return left**right
        raise ValueError("operator is outside the restricted grammar")
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sqrt"
        and len(node.args) == 1
        and not node.keywords
    ):
        return sympy.sqrt(_build_sympy(node.args[0], sympy))
    raise ValueError("syntax is outside the restricted grammar")


def _restricted_symbolic(value: str, sympy: Any) -> Any | None:
    expression = _restricted_latex_to_expression(value)
    if expression is None:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        return None
    if sum(1 for _ in ast.walk(tree)) > _MAX_AST_NODES:
        return None
    try:
        return _build_sympy(tree, sympy)
    except (ArithmeticError, TypeError, ValueError):
        return None


@contextmanager
def _simplify_alarm() -> Any:
    if (
        threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
        or signal.getitimer(signal.ITIMER_REAL)[0] > 0
    ):
        raise _SymbolicTimeout
    previous_handler = signal.getsignal(signal.SIGALRM)

    def timeout_handler(signum: int, frame: Any) -> None:
        del signum, frame
        raise _SymbolicTimeout

    signal.signal(signal.SIGALRM, timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, _SIMPLIFY_TIMEOUT_SECONDS)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _symbolically_equal(left: str, right: str) -> bool:
    try:
        # Import before arming the timer so module initialization is not charged
        # to an individual answer, while all untrusted parsing/construction is.
        import sympy  # type: ignore

        with _simplify_alarm():
            left_expression = _restricted_symbolic(left, sympy)
            right_expression = _restricted_symbolic(right, sympy)
            if left_expression is None or right_expression is None:
                return False
            return sympy.simplify(left_expression - right_expression) == 0
    except (_SymbolicTimeout, ArithmeticError, TypeError, ValueError):
        return False


def score_answer(text: str, row: Mapping[str, Any]) -> bool:
    """Score a generated final answer against a canonical public-data row."""
    predicted = extract_final_answer(text)
    if predicted is None:
        return False
    gold = str(row["gold_answer"]).strip()
    task = str(row.get("task", ""))
    if task in _MULTIPLE_CHOICE_TASKS:
        gold_label = re.fullmatch(r"[A-Da-d]", gold)
        predicted_label = re.fullmatch(
            r"\(?([A-Da-d])\)?(?:[.)](?:\s*\S.*)?)?", predicted
        )
        if gold_label and predicted_label:
            return predicted_label.group(1).upper() == gold_label.group(0).upper()
    predicted_number, gold_number = _numeric(predicted), _numeric(gold)
    if predicted_number is not None and gold_number is not None:
        return predicted_number == gold_number
    if _symbolically_equal(predicted, gold):
        return True

    def normalize(value: str) -> str:
        normalized = _SPACE_RE.sub(" ", value).strip()
        if task in _MULTIPLE_CHOICE_TASKS and re.fullmatch(r"[A-Da-d]", normalized):
            return normalized.upper()
        if task in _MATH_TASKS:
            return normalized
        return normalized.casefold()

    return normalize(predicted) == normalize(gold)


def render_openhermes(conversations: Sequence[Mapping[str, Any]], mode: str) -> str:
    if mode not in {"conversation", "instruction"}:
        raise ValueError("OpenHermes mode must be 'conversation' or 'instruction'")
    rendered: list[str] = []
    for message in conversations:
        role = str(message.get("from", message.get("role", ""))).strip().casefold()
        content = message.get("value", message.get("content"))
        if not role or not isinstance(content, str) or not content.strip():
            continue
        canonical_role = {"human": "user", "gpt": "assistant"}.get(role, role)
        if mode == "instruction" and canonical_role == "assistant":
            break
        rendered.append(
            f"<|im_start|>{canonical_role}\n{content.strip()}<|im_end|>\n"
        )
    return "".join(rendered).strip()
