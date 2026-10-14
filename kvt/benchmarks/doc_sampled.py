"""Document-sampled long-QA evals: a fixed number of documents x a fixed number of questions per document.

The base QuALITY / ContractNLI evals take whole documents in hash order until 500 questions (28 / 29 documents,
13-34 questions each). These variants take 50 documents x 10 questions = 500 questions instead: twice the
independent documents (the unit the document-clustered CIs resample) at the same question count, and every
document weighs the same. Documents follow the base eval's hash order (the base's documents come first), skipping
any with fewer than 10 questions (none: QuALITY has 13-20 per article, ContractNLI 17 per contract).
BAMBOO keeps its base eval (all 84 rows; papers carry only 1-5 questions).

ContractNLI's canonical question line also changes (see `_TAILS`): the week-0 prompt said "Answer Yes, No, or Not
mentioned." and then listed the options as letters, which conflicts with answering by letter.

Registered as `quality_d50q10` and `contractnli_d50q10` (letters: `<name>_abcd`; thinking: `<name>_think` in
kvt/reason_benches.py; question-only floors: `<name>_qonly` in qonly.py).
"""

from __future__ import annotations

import dataclasses

from . import contractnli, quality  # noqa: F401  (ensure the base specs are registered)
from .spec import BENCHMARKS, register, with_doc_sampling

N_DOCS, QUESTIONS_PER_DOC = 50, 10
# ContractNLI's canonical question drops "Answer Yes, No, or Not mentioned." (contractnli.tail_options_only), so the
# lettered prompt and the thinking prompt ask for the answer in one way only. The week-0 `contractnli` keeps its prompt.
_TAILS = {"contractnli": contractnli.tail_options_only}
DOC_SAMPLED = tuple(
    register(dataclasses.replace(with_doc_sampling(BENCHMARKS[b], N_DOCS, QUESTIONS_PER_DOC),
                                 build_tail=_TAILS.get(b, BENCHMARKS[b].build_tail))).name
    for b in ("quality", "contractnli"))
