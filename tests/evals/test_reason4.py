"""reason4 evals: length buckets and ZebraLogic difficulty groups, the GSM-Infinite / DocMath scorers against the
official rules, the three loaders on synthetic pins (pairing, buckets, round-robin cells) and the official prompt
text with the context as the mapped piece."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from h_evals_util import RULES

from kvt.config.load import load_evals
from kvt.evals.benches import reason
from kvt.evals.benches.reason import DocMathBench, GsmInfBench, LongReasonBench, length_bucket
from kvt.evals.benches.reasoning import zebra_bucket
from kvt.evals.protocol import _chat_parts
from kvt.scoring.docmath import docmath_correct, normalize
from kvt.scoring.gsminf import official_answer


def test_length_buckets() -> None:
    lim = RULES.bench("longreason")
    assert [length_bucket(c, lim) for c in (0, 4 * 16383, 4 * 16384, 4 * 65535, 4 * 65536, 10**7)] == [
        "0-16k", "0-16k", "16k-64k", "16k-64k", "64k+", "64k+"]


def test_zebra_groups_match_the_paper() -> None:
    """Lin et al. 2025: small < 1e3 <= medium < 1e6 <= large < 1e10 <= xlarge over the 25 grid sizes."""
    sizes = [f"{n}x{m}" for n in range(2, 7) for m in range(2, 7)]
    groups: dict[str, list[str]] = {}
    for s in sizes:
        groups.setdefault(zebra_bucket(s), []).append(s)
    assert groups["small"] == ["2x2", "2x3", "2x4", "2x5", "2x6", "3x2", "3x3", "4x2"]
    assert groups["medium"] == ["3x4", "3x5", "3x6", "4x3", "4x4", "5x2", "6x2"]
    assert groups["large"] == ["4x5", "4x6", "5x3", "5x4", "6x3"]
    assert groups["xlarge"] == ["5x5", "5x6", "6x4", "6x5", "6x6"]


@pytest.mark.parametrize(("text", "want"), [
    ("Define F as 6. Answer: 6.", 6),
    ("The final answer: answer: 12.", 12),
    ("so it is 14.", 14),
    (r"thus \boxed{7}", 7),
    ("Answer: six. so the total is 5.", 5),          # first keyword not an integer: the next one
    ("ANSWER: 3", 3),                                # case-insensitive, no end mark: to the end
    ("no number here", None),
])
def test_gsminf_official_extraction(text: str, want: int | None) -> None:
    assert official_answer(text) == want


@pytest.mark.parametrize(("text", "gold", "want"), [
    ("Therefore, the answer is 35.47%.", 0.3547, True),          # percent vs fraction (x100)
    ("Therefore, the answer is $1,181 million.", 1181.0, True),
    ("Therefore, the answer is 12.3.", 12.31, True),              # 0.08% off: within the 0.15% tolerance
    ("Therefore, the answer is 12.0.", 12.31, False),
    ("the answer is **2.5**", 2.5, True),
    (r"so \boxed{-4.2}", -4.2, True),
    ("Therefore, the answer is 7.", 7000.0, True),               # a power-of-ten scale
    ("I cannot tell.", 1.0, False),
])
def test_docmath_official_comparison(text: str, gold: float, want: bool) -> None:
    assert docmath_correct(text, gold)[1] is want


def test_docmath_normalize() -> None:
    assert normalize("10^6") == 1e6 and normalize("1,234.5") == 1234.5 and normalize("(a)") is None
    assert normalize("1, 2") is None and normalize("__import__('os')") == 0.0   # no eval of model text


def _parquet(path, rows) -> None:  # noqa: ANN001
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def _longreason_pin(roots) -> None:  # noqa: ANN001
    repo, rev, files = reason.LONGREASON
    pin = RULES.bench("longreason")["pin"]
    size = {"8k": 20_000, "32k": 100_000, "128k": 400_000}
    for f in files:
        split = f.removeprefix("data/").split("-")[0]
        part = 0 if "00000-of" in f else 1
        rows = [{"example_idx": f"q{i}", "background": "b" * size[split], "final_inquiry": f"Q{i}?\nA. x\nB. y",
                 "answer": "AB"[i % 2]} for i in range(3) if (i % 2 == part or split != "128k")]
        _parquet(roots / "data" / str(pin) / reason._pin_dir(repo, rev) / f, rows)


def test_longreason_pairs_base_questions_across_buckets(roots) -> None:
    _longreason_pin(roots)
    items = LongReasonBench(name="longreason").items("eval", prompt=load_evals().evals["longreason@on"].prompt,
                                                     rules=RULES)
    assert len(items) == 9
    first = items[0].id.split(":")[1]
    assert [it.id for it in items[:3]] == [f"8k:{first}", f"32k:{first}", f"128k:{first}"]   # paired, in order
    assert [it.meta["bucket"] for it in items[:3]] == ["0-16k", "16k-64k", "64k+"]
    assert len({it.gold for it in items[:3]}) == 1 and len({it.doc for it in items[:3]}) == 1


def test_gsminf_cells_round_robin(roots) -> None:
    pin = RULES.bench("gsminf")["pin"]
    rows = [{"subset": s, "length": n, "op": op, "id": i, "template": "crazy_zootopia", "mode": "normalforward",
             "problem": "p" * (50_000 if n == "16k" else 120_000), "question": "How many?", "answer": 3,
             "instruction": "Rules. Final answer needs to be presented in the format 'Answer: xxx'."}
            for n in ("16k", "32k") for s in ("hard", "medium") for op in (5, 6) for i in range(2)]
    for j, r in enumerate(rows):
        r["question"] = f"How many? ({j})"           # distinct content; the dataset's ids repeat
        r["id"] = 7
    _parquet(roots / "data" / str(pin) / reason.GSMINF_FILE, rows)
    spec = load_evals().evals["gsminf@on"]
    items = GsmInfBench(name="gsminf").items("eval", prompt=spec.prompt, rules=RULES)
    assert len(items) == 16
    assert {it.meta["bucket"] for it in items[:8]} == {"0-16k", "16k-64k"}    # first round: one item per cell
    assert len({(it.meta["length"], it.meta["subset"], it.meta["op"]) for it in items[:8]}) == 8
    it = items[0]
    question, first = _chat_parts(spec, it, qonly=False)
    assert first.startswith("Problem: ppp") and first.endswith("\n\n")
    assert question.split("\n\n", 1)[1] == "Rules. Final answer needs to be presented in the format 'Answer: xxx'."


def test_docmath_loader_and_prompt(roots) -> None:
    repo, rev, files = reason.DOCMATH
    pin = RULES.bench("docmath")["pin"]
    for f in files:
        rows = [{"question_id": f"{f[-20:-8]}-{i}", "question": "What is the ratio?",
                 "paragraphs": ["| a | 1 |", "text " * (i * i * 20_000)], "ground_truth": 0.5 + i}
                for i in range(3)]
        _parquet(roots / "data" / str(pin) / reason._pin_dir(repo, rev) / f, rows)
    spec = load_evals().evals["docmath@on"]
    items = DocMathBench(name="docmath").items("eval", prompt=spec.prompt, rules=RULES)
    assert len(items) == 6 and {it.meta["split"] for it in items} == {"testmini", "test"}
    assert {it.meta["bucket"] for it in items} == {"0-16k", "16k-64k", "64k+"}
    question, first = _chat_parts(spec, items[0], qonly=False)
    assert first.startswith("| a | 1 |\n")
    assert question.startswith("Question: What is the ratio?\n\nLet's think step by step") and \
        question.endswith("'Therefore, the answer is {final answer}'. The final answer should be a numeric value.")


def test_longreason_prompt_is_the_official_text(roots) -> None:
    _longreason_pin(roots)
    spec = load_evals().evals["longreason@on"]
    it = LongReasonBench(name="longreason").items("eval", prompt=spec.prompt, rules=RULES)[0]
    question, first = _chat_parts(spec, it, qonly=False)
    assert first == "### Background Information\n" + "b" * 20_000 + "\n\n"
    assert question.startswith("### Question about the Background Information\nQ") and question.endswith(
        "Provide the final answer on the last line using “The answer is” + option (represented by A, B, C, D, E).")
