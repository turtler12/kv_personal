"""Question-only (null-context) controls for the long-context benchmarks (1006 sweep audit).

Same rows as the base benchmark (same selection namespace and group key), but the document is
replaced by a fixed placeholder, so a model can only answer from the question + options (label
priors, world knowledge). The native B->B / A->A accuracies on these variants are the floor that a
context-transfer gain on the real benchmark has to clear. Registered as `<base>_qonly`.
"""

from __future__ import annotations

import dataclasses

from . import bamboo, contractnli, doc_sampled, evidence_inference, findver, longbench2, longhealth, marathon_wiki, quality  # noqa: F401  (ensure the base specs are registered)
from .spec import BENCHMARKS, register

PLACEHOLDER = "(document omitted)\n\n"

for _base in ("quality", "contractnli", "bamboo_paperqa_16k", "findver", "marathon_wiki", "evidence_inference",
              "longbench2_28k", "longhealth_test",
              *doc_sampled.DOC_SAMPLED):
    register(dataclasses.replace(BENCHMARKS[_base], name=f"{_base}_qonly",
                                 build_context=lambda m: PLACEHOLDER))
