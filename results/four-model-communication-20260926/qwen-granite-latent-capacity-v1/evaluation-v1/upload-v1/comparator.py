"""Apply the predeclared GH capacity gates to the fixed paired DEV64.

This is a pure metadata comparator. The caller must separately accept execution,
physical source-zero controls, branch contribution evidence, and endpoint
inventories. A relative pass never qualifies a route or establishes a speedup.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping, Sequence


CAMPAIGN = Path(__file__).resolve().parents[2]
REFERENCE_PATH = CAMPAIGN / (
    "qwen-granite-matched-fresh-coverage-v1/evaluation-v1/compare_matched_fresh.py"
)
REFERENCE_SHA256 = "7f865dc6cd0c7e0513f524c2798c5349d768c95a4dc243660dc5dedaead85b15"
CANDIDATES = (
    "fixed_capacity_control_endpoint_03456",
    "independent_rank64_treatment_endpoint_03456",
)
CLASSIFICATIONS = {
    "FRESH_COVERAGE_RELATIVE_EVIDENCE_SUPPORTED": "LATENT_CAPACITY_RELATIVE_EVIDENCE_SUPPORTED",
    "FRESH_COVERAGE_HARMFUL_TRADEOFF": "LATENT_CAPACITY_HARMFUL_TRADEOFF",
    "FRESH_COVERAGE_NOT_SUPPORTED": "LATENT_CAPACITY_NOT_SUPPORTED",
}


class ComparisonError(ValueError):
    pass


def _reference() -> Any:
    descriptor = os.open(REFERENCE_PATH, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ComparisonError("comparison reference is not regular")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            raw = stream.read()
        identities = {
            (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)
            for value in (before, os.fstat(descriptor), REFERENCE_PATH.lstat())
        }
        if len(identities) != 1 or hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
            raise ComparisonError("frozen comparison reference changed")
    finally:
        os.close(descriptor)
    reference = types.ModuleType("fixed_latent_capacity_comparison_reference")
    reference.__file__ = str(REFERENCE_PATH)
    exec(compile(raw, str(REFERENCE_PATH), "exec"), reference.__dict__)
    # Only the prospectively fixed candidate labels change. The row validator,
    # cohort checks, paired arithmetic, and per-bucket gate functions stay exact.
    setattr(reference, "CANDIDATES", CANDIDATES)
    return reference


def summarize(
    rows: Mapping[str, Sequence[Mapping[str, Any]]],
    frozen_dev_cases: Sequence[Mapping[str, Any]],
    training_cases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    reference = _reference()
    result = reference.summarize(rows, frozen_dev_cases, training_cases)
    result.update(
        {
            "schema": "qwen-granite-latent-capacity-comparison/v1",
            "classification": CLASSIFICATIONS[result["classification"]],
            "baseline_cumulative_updates": 3456,
            "candidate_cumulative_updates": 3456,
            "shared_starting_updates": 2496,
            "added_optimizer_steps_each": 960,
            "intervention_includes_training_composition_and_order": False,
            "intervention_includes_independent_encoding_and_alignment": True,
            "capacity_rank": 64,
            "added_trainable_parameters": 15_728_640,
            "branch_execution_and_parameter_inventory_acceptance_required": True,
            "speedup_demonstrated": False,
            "reference_comparator_sha256": REFERENCE_SHA256,
        }
    )
    return result
