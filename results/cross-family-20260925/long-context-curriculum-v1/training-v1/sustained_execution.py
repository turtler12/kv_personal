"""CPU-only update-129 sustained-execution gate for the long training run."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch


MICRO_EVENTS = (
    "microbatch:before-forward",
    "microbatch:before-backward",
    "microbatch:before-cleanup",
    "microbatch:after-cleanup",
)
STAGE_MEMORY_EVENTS = (
    (0, "selection-baseline", "baseline:before-evaluation:before-cleanup"),
    (0, "selection-baseline", "baseline:before-evaluation:after-cleanup"),
    (0, "selection-baseline", "baseline:after-evaluation:before-cleanup"),
    (0, "selection-baseline", "baseline:after-evaluation:after-cleanup"),
    (128, "selection-00128", "selection-00128:after-evaluation:before-cleanup"),
    (128, "selection-00128", "selection-00128:after-evaluation:after-cleanup"),
)
MEMORY_FIELDS = (
    "current_allocated_bytes",
    "driver_allocated_bytes",
    "recommended_max_bytes",
)


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _binding(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
    }


def _finite(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value >= 0
    )


def _audit_gradients(path: Path, expected: list[str]) -> list[dict[str, Any]]:
    rows = _rows(path)
    if len(expected) != 129 or len(set(expected[:128])) != 128:
        raise ValueError(
            "expected schedule must contain 129 ordered IDs with 128 unique first-epoch IDs"
        )
    counts = Counter(expected)
    if expected[128] not in expected[:128] or sorted(counts.values()) != [1] * 127 + [
        2
    ]:
        raise ValueError(
            "update 129 must be the scheduled second visit after one complete unique epoch"
        )
    if len(rows) != 129 or [row.get("step") for row in rows] != list(range(1, 130)):
        raise ValueError(
            "gradient records must contain exactly sequential updates 1 through 129"
        )
    if [row.get("case_id") for row in rows] != expected:
        raise ValueError("gradient records differ from the frozen 129-update schedule")
    for row in rows:
        forwards = row.get("forwards")
        if (
            row.get("questions") != 8
            or row.get("target_forwards") != 8
            or row.get("optimizer_steps") != 1
            or row.get("finite_grad_norm") is not True
            or not _finite(row.get("grad_norm"))
            or any(not _finite(row.get(key)) for key in ("loss", "ce_mean", "mse_mean"))
            or not isinstance(forwards, list)
            or len(forwards) != 8
            or any(forward.get("batch_size") != 1 for forward in forwards)
        ):
            raise ValueError(
                f"invalid finite microbatch gradient record at step {row.get('step')}"
            )
    if sum(row["questions"] for row in rows) != 1032:
        raise ValueError("129 updates must cover exactly 1,032 supervised questions")
    return rows


def _audit_mapped(path: Path, expected_ids: list[str] | None) -> list[dict[str, Any]]:
    rows = _rows(path)
    ids = [row.get("case") for row in rows]
    if (
        len(rows) != 256
        or any(not isinstance(case_id, str) for case_id in ids)
        or len(set(ids)) != 256
    ):
        raise ValueError(f"mapped development rows incomplete: {path}")
    if expected_ids is not None and (
        len(expected_ids) != 256 or set(ids) != set(expected_ids)
    ):
        raise ValueError(
            f"mapped development IDs differ from frozen development: {path}"
        )
    for row in rows:
        lengths = row.get("target_forward_lengths")
        if (
            row.get("arm") != "mapped"
            or row.get("target_context_prefilled") is not False
            or not isinstance(row.get("source_tokens"), int)
            or row["source_tokens"] <= 0
            or not isinstance(lengths, list)
            or not lengths
            or lengths[0] != row.get("target_input_tokens")
            or any(length != 1 for length in lengths[1:])
        ):
            raise ValueError(
                f"mapped development row is not source-only suffix execution: {path}"
            )
    return rows


def _audit_memory(path: Path, expected: list[str]) -> list[dict[str, Any]]:
    rows = _rows(path)
    if len(rows) != 129 * 34 + len(STAGE_MEMORY_EVENTS):
        raise ValueError(
            "memory audit requires 34 events/update plus six evaluation cleanup events"
        )
    by_step: dict[int, list[dict[str, Any]]] = {step: [] for step in range(1, 130)}
    stage_events = []
    for row in rows:
        step = row.get("step")
        if row.get("memory_fraction") != 0.75 or any(
            not _finite(row.get(field)) for field in MEMORY_FIELDS
        ):
            raise ValueError("memory event contains an invalid allocation sample")
        if row.get("case_id") is None:
            stage_events.append(row)
            continue
        if (
            step not in by_step
            or row.get("case_id") != expected[step - 1]
            or row.get("stage") != f"update-{step:05d}"
        ):
            raise ValueError("memory event schedule identity invalid")
        by_step[step].append(row)
    if Counter(
        (row.get("step"), row.get("stage"), row.get("event")) for row in stage_events
    ) != Counter(STAGE_MEMORY_EVENTS):
        raise ValueError("evaluation cleanup memory events invalid")
    expected_micro_pairs = Counter(
        (event, microbatch) for event in MICRO_EVENTS for microbatch in range(8)
    )
    for step, events in by_step.items():
        update_names = Counter(
            row.get("event") for row in events if row.get("event") not in MICRO_EVENTS
        )
        micro_pairs = Counter(
            (row.get("event"), row.get("microbatch"))
            for row in events
            if row.get("event") in MICRO_EVENTS
        )
        if (
            update_names
            != Counter({"update:after-zero-grad-cleanup": 1, "update:after-step": 1})
            or micro_pairs != expected_micro_pairs
        ):
            raise ValueError(f"memory event coverage invalid at update {step}")
    return rows


def _audit_candidates(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or [row.get("step") for row in value] != [0, 128]:
        raise ValueError(
            "selection candidates at update 129 must contain only baseline and step 128"
        )
    if any(
        not _finite(row.get("accuracy"))
        or row["accuracy"] > 1
        or not _finite(row.get("mean_gold_first_token_nll"))
        for row in value
    ):
        raise ValueError("selection candidate metric invalid")
    return value


def _audit_progress(path: Path, expected: list[str]) -> None:
    value = json.loads(path.read_text())
    coverage = value.get("coverage")
    counts = Counter(expected)
    if (
        value.get("step") != 129
        or value.get("total_supervised_questions") != 1032
        or not isinstance(coverage, dict)
        or coverage != {case_id: count * 8 for case_id, count in counts.items()}
    ):
        raise ValueError("durable update-129 training progress or coverage invalid")


def _audit_checkpoint(candidate_path: Path, original_path: Path) -> int:
    candidate = torch.load(
        candidate_path, map_location="cpu", weights_only=True, mmap=True
    )
    original = torch.load(
        original_path, map_location="cpu", weights_only=True, mmap=True
    )
    if candidate.get("step") != 128 or any(
        "optimizer" in key.lower() for key in candidate
    ):
        raise ValueError("step-128 checkpoint identity or no-resume contract invalid")
    for key in ("source", "target", "shape", "rank", "alignment"):
        if candidate.get(key) != original.get(key):
            raise ValueError(f"step-128 checkpoint {key} differs from v8")
    before, after = original.get("state_dict"), candidate.get("state_dict")
    if (
        not isinstance(before, dict)
        or not isinstance(after, dict)
        or set(before) != set(after)
    ):
        raise ValueError("checkpoint state dictionaries differ")
    changed = 0
    for name in before:
        old, new = before[name], after[name]
        if (
            not isinstance(old, torch.Tensor)
            or not isinstance(new, torch.Tensor)
            or old.shape != new.shape
        ):
            raise ValueError(f"checkpoint tensor shape changed: {name}")
        if new.is_floating_point() and not bool(torch.isfinite(new).all()):
            raise ValueError(f"checkpoint tensor is nonfinite: {name}")
        if name in {"weight", "bias", "down", "up"} and not torch.equal(old, new):
            changed += 1
    if changed == 0:
        raise ValueError(
            "step-128 checkpoint contains no changed trainable adapter tensor"
        )
    return changed


def audit_sustained_execution(
    output: Path,
    original_checkpoint: Path,
    expected_case_ids: list[str],
    expected_dev_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Fail closed unless update 129 proves sustained execution can continue."""
    paths = {
        "gradients": output / "gradient-records.jsonl",
        "memory": output / "memory-events.jsonl",
        "baseline_rows": output / "selection-baseline-v8-mapped-rows.jsonl",
        "step128_rows": output / "selection-step-00128-mapped-rows.jsonl",
        "step128_checkpoint": output / "step-00128.pt",
        "candidates": output / "selection-candidates.json",
        "progress": output / "training-progress.json",
        "original_checkpoint": original_checkpoint,
    }
    gradients = _audit_gradients(paths["gradients"], expected_case_ids)
    memory = _audit_memory(paths["memory"], expected_case_ids)
    baseline = _audit_mapped(paths["baseline_rows"], expected_dev_ids)
    step128 = _audit_mapped(paths["step128_rows"], expected_dev_ids)
    candidates = _audit_candidates(paths["candidates"])
    _audit_progress(paths["progress"], expected_case_ids)
    changed = _audit_checkpoint(paths["step128_checkpoint"], original_checkpoint)
    return {
        "schema": "long-context-sustained-execution/v1",
        "completed_update": 129,
        "gradient_records": len(gradients),
        "supervised_questions": 1032,
        "memory_events": len(memory),
        "mapped_rows": {"baseline": len(baseline), "step128": len(step128)},
        "selection_candidates": len(candidates),
        "changed_trainable_tensors": changed,
        "max_current_allocated_bytes": max(
            row["current_allocated_bytes"] for row in memory
        ),
        "max_driver_allocated_bytes": max(
            row["driver_allocated_bytes"] for row in memory
        ),
        "max_recommended_max_bytes": max(
            row["recommended_max_bytes"] for row in memory
        ),
        "observed_samples_not_hardware_peaks": True,
        "memory_fraction": 0.75,
        "optimizer_resumed": False,
        "execution_only": True,
        "quality_certified": False,
        "bindings": {label: _binding(path) for label, path in paths.items()},
    }


__all__ = ["audit_sustained_execution"]
