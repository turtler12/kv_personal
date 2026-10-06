"""Apply the predeclared H primary-capacity gates to the fixed paired DEV64.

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
    "olmo-granite-two-source-gate-v1/evaluation-v1/compare_two_source_gate.py"
)
REFERENCE_SHA256 = "08219ee6d2c24a4875b34b0b3ec03bdd92339af0d2c500b469e221b63d6fc731"
CANDIDATES = (
    "fixed_primary_control_endpoint_02048",
    "independent_rank64_treatment_endpoint_02048",
)
CLASSIFICATIONS = {
    "TWO_SOURCE_GATE_ABSOLUTE_EVIDENCE_SUPPORTED": "PRIMARY_CAPACITY_ABSOLUTE_EVIDENCE_SUPPORTED",
    "TWO_SOURCE_GATE_RELATIVE_EVIDENCE_ONLY": "PRIMARY_CAPACITY_RELATIVE_EVIDENCE_ONLY",
    "TWO_SOURCE_GATE_INTERVENTION_NOT_SUPPORTED": "PRIMARY_CAPACITY_INTERVENTION_NOT_SUPPORTED",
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
) -> dict[str, Any]:
    reference = _reference()
    result = reference.summarize(rows, frozen_dev_cases)
    result.pop("plan_sha256")
    result.pop("prospective_inputs_sha256")
    result.update(
        {
            "schema": "olmo-granite-primary-capacity-comparison/v1",
            "classification": CLASSIFICATIONS[result["classification"]],
            "baseline_cumulative_updates": 2048,
            "candidate_cumulative_updates": 2048,
            "shared_starting_updates": 0,
            "added_optimizer_steps_each": 2048,
            "intervention_includes_training_composition_and_order": False,
            "intervention_includes_independent_encoding_and_alignment": True,
            "capacity_rank": 64,
            "proposal_sha256": "eb3b9cd85842b8c4334ac2163952356b661fac5049d9dac0d407787e7d8a798c",
            "mechanism_identified": False,
            "added_trainable_parameters": 47_185_920,
            "branch_execution_and_parameter_inventory_acceptance_required": True,
            "speedup_demonstrated": False,
            "reference_comparator_sha256": REFERENCE_SHA256,
        }
    )
    return result
