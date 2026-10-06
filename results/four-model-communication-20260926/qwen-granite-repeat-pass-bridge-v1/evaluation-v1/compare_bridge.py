"""Pure same-cohort bridge arithmetic; execution acceptance is a prerequisite."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import types
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent.parent / "qwen-granite-repeat-pass-v1/evaluation-resource-contract-v1/compare_repeat_pass.py"
PRIOR_SHA256 = "b3c1cd26e2627176034657a7dd9d6c186c749a83b782693031bd91ce8396c5d9"
LABELS = ("current_endpoint_00576", "accepted_endpoint_01536", "repeat_pass_endpoint_02496")
FLAGS = {key: False for key in ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")}


class ComparisonError(ValueError):
    pass


def prior() -> Any:
    fd = os.open(PRIOR, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ComparisonError("comparison helper must be regular")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            raw = stream.read()
        after, current = os.fstat(fd), PRIOR.lstat()
        if len({(x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns) for x in (before, after, current)}) != 1 or hashlib.sha256(raw).hexdigest() != PRIOR_SHA256:
            raise ComparisonError("frozen comparison helper changed")
    finally:
        os.close(fd)
    module = types.ModuleType("frozen_repeat_comparator_for_bridge")
    module.__file__ = str(PRIOR)
    exec(compile(raw, str(PRIOR), "exec"), module.__dict__)
    return module


def encoded(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _scope(helper: Any, rows: Mapping[str, Sequence[Mapping[str, Any]]], cases: Sequence[Mapping[str, Any]], pair: tuple[str, str], *, bridge: bool) -> dict[str, Any]:
    # Only dictionary labels are adapted to the frozen pair kernel. Rows are not
    # edited, and all three candidates share the same validated native identities.
    aliases = dict(zip(helper.CANDIDATES, pair, strict=True))
    adapted = {alias: rows[label] for alias, label in aliases.items()}
    cohort = helper._validate_scope(adapted, cases, "dev", helper._helper("validation"))
    reference = helper._helper("gates").summarize({"initialized_start": rows[pair[0]], "endpoint": rows[pair[1]]})

    def metrics(selected: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
        result = helper._pair(selected)
        for key in ("candidates", "absolute_references_by_candidate"):
            result[key] = {aliases[alias]: value for alias, value in result[key].items()}
        return result

    buckets, quartiles = {}, {}
    for bucket in helper.BUCKETS:
        selected = {alias: [row for row in items if row["bucket"] == bucket] for alias, items in adapted.items()}
        buckets[bucket] = {**metrics(selected), "relative_gates": reference["buckets"][bucket]["gates"], "all_relative_gates_passed": reference["buckets"][bucket]["all_gates_passed"]}
        quartiles[bucket] = {}
        for quartile in helper.QUARTILES:
            ids = {item["case_id"] for item in cohort if item["bucket"] == bucket and item["quartile"] == quartile}
            quartiles[bucket][quartile] = metrics({alias: [row for row in items if row["case_id"] in ids] for alias, items in adapted.items()})
    classification = helper.CLASSIFICATIONS[reference["classification"]]
    if bridge:
        classification = {
            "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED": "BRIDGE_RELATIVE_GATES_PASSED",
            "REPEAT_PASS_HARMFUL_TRADEOFF": "BRIDGE_HARMFUL_TRADEOFF",
            "REPEAT_PASS_NOT_SUPPORTED": "BRIDGE_RELATIVE_GATES_FAILED",
        }[classification]
    return {"classification": classification, "buckets": buckets, "quartiles": quartiles,
            "relative_gates_descriptive_only": bridge, "absolute_references_descriptive_only": True, **FLAGS}


def summarize(rows: Mapping[str, Sequence[Mapping[str, Any]]], cases: Sequence[Mapping[str, Any]], accepted_repeat_dev: Mapping[str, Any]) -> dict[str, Any]:
    if set(rows) != set(LABELS):
        raise ComparisonError("expected exactly the three fixed checkpoints")
    helper = prior()
    repeat = _scope(helper, rows, cases, (LABELS[1], LABELS[2]), bridge=False)
    if encoded(repeat) != encoded(accepted_repeat_dev):
        raise ComparisonError("accepted repeat-pass DEV summary changed")
    bridge = _scope(helper, rows, cases, (LABELS[0], LABELS[1]), bridge=True)
    contrast = {bucket: {
        "mean_kl_gain_576_to_1536": bridge["buckets"][bucket]["mean_kl_gain"],
        "mean_kl_gain_1536_to_2496": repeat["buckets"][bucket]["mean_kl_gain"],
        "difference_between_interval_gains": bridge["buckets"][bucket]["mean_kl_gain"] - repeat["buckets"][bucket]["mean_kl_gain"],
    } for bucket in helper.BUCKETS}
    return {"schema": "qwen-granite-repeat-pass-bridge-comparison/v1", "classification": "BRIDGE_DIAGNOSTIC_COMPLETE_UNQUALIFIED",
            "trajectory": list(LABELS), "comparisons": {"steps_576_to_1536": bridge, "steps_1536_to_2496": repeat},
            "descriptive_interval_contrast": contrast, "relative_gates": helper._helper("gates").GATES,
            "accepted_repeat_dev_summary_sha256": hashlib.sha256(encoded(repeat)).hexdigest(),
            "accepted_repeat_replayed_exactly": True, "mechanism_identified": False,
            "execution_acceptance_required": True, "new_training_performed": False,
            "helper_sha256s": {"repeat_comparator": PRIOR_SHA256, **{key: value[1] for key, value in helper.HELPERS.items()}}, **FLAGS}
