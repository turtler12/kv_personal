"""ContractNLI (Koreeda & Manning, 2021): document-level NLI over real NDAs from SEC EDGAR.

Each contract is paired with the same 17 lawyer-written hypotheses (e.g. "Receiving Party shall
not reverse engineer any objects which embody Disclosing Party's Confidential Information"),
labelled entailed / contradicted / not mentioned. We use the full-document variant
(`contractnli_b`, test split: 2,091 pairs over 122 contracts), framed as a 3-option question.

Why it is here: real legal text, ~17 questions per document (ideal for amortizing the context
prefill: one contract prefill serves all its hypotheses), and every contract fits the 32k
window (~2.8k tokens mean, ~10.5k max).

Dataset notes (verified against the revision below):
  - The HF repo is script-based, which `datasets>=4` no longer runs, so we read the Hub's
    auto-converted parquet (refs/convert/parquet), pinned by commit.
  - ClassLabel order is 0=contradiction, 1=entailment, 2=neutral -> choices No/Yes/Not mentioned.
  - Labels are imbalanced (test: 46% entailment, 43% neutral, 11% contradiction), so the
    majority-class baseline (~0.46) sits well above the 1/3 chance floor used for retention.
  - Options are scored by mean token NLL like every benchmark here; " Not mentioned" is two
    tokens, which can shift its mean NLL relative to the one-token options.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .spec import mc_benchmark, register

_REV = "8fe14d1a5dc3f17a6dcf0d6320137965890a555f"  # kiddothe2b/contract-nli refs/convert/parquet
_URL = (
    "https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/"
    f"{_REV}/contractnli_b/test/0000.parquet"
)
_CHOICES = (" No", " Yes", " Not mentioned")  # aligned with ClassLabel 0/1/2


def _records() -> Any:
    from datasets import load_dataset  # lazy

    return load_dataset("parquet", data_files={"test": _URL}, split="test")


def _context(m: Mapping[str, Any]) -> str:
    """Prefill span: the full contract."""
    return f"Contract:\n{m['premise']}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    """Per-question span: one hypothesis + the answer cue."""
    return (
        f"Hypothesis: {m['hypothesis']}\n"
        "Question: According to the contract, is the hypothesis true? "
        "Answer Yes, No, or Not mentioned.\nAnswer:"
    )


def tail_options_only(m: Mapping[str, Any]) -> str:
    """Per-question span for the canonical eval (``contractnli_d50q10``): the question WITHOUT "Answer Yes, No, or Not
    mentioned." -- the options are listed as letters right after it, so the answer format is stated once: by the
    ``Answer:`` cue (reasoning off) or by the think-then-answer-with-the-letter instruction (reasoning on)."""
    return f"Hypothesis: {m['hypothesis']}\nQuestion: According to the contract, is the hypothesis true?\nAnswer:"


register(mc_benchmark(
    "contractnli",
    dataset_id="kiddothe2b/contract-nli",
    revision=_REV,
    split="test",
    question_key="hypothesis",
    choices=lambda m: list(_CHOICES),
    label="label",
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="premise",              # whole contracts -> one prefill serves ~17 hypotheses
    metadata_keys=("premise", "hypothesis", "label"),
    num_choices=3,
    examples=500,
))
