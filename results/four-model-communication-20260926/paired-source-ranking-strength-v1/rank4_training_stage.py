"""Thin rank-four bridge into the frozen coverage training stage."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any


class Rank4StageError(RuntimeError):
    """The rank-four derived schedule or frozen bridge changed."""


class _ScheduleView(Mapping[str, Any]):
    def __init__(self, original: Mapping[str, Any]) -> None:
        self._original = original

    def __getitem__(self, key: str) -> Any:
        if key == "rank4":
            return self._original["broad"]
        return self._original[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._original)

    def __len__(self) -> int:
        return len(self._original)


class _PreparedView(Mapping[str, Any]):
    def __init__(self, original: Mapping[str, Any]) -> None:
        self._original = original
        self._schedules = _ScheduleView(original["schedules"])

    def __getitem__(self, key: str) -> Any:
        return self._schedules if key == "schedules" else self._original[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._original)

    def __len__(self) -> int:
        return len(self._original)

    def items(self) -> Any:
        # Frozen validation hashes the unmodified prepared object through items().
        return self._original.items()


def run_rank4_training_stage(
    output: Any,
    plan: Mapping[str, Any],
    core: Mapping[str, Any],
    device: Any,
    pilot_runtime: Any,
    prepared: Mapping[str, Any],
    capture_manifest_path: Any,
    parent_checkpoint_path: Any,
    *,
    coverage_stage: Any,
    rank4_train: Any,
    canonical_sha256: Any,
) -> dict[str, Any]:
    """Execute the frozen stage with an explicit derived rank4 schedule alias."""

    original_hash = canonical_sha256(prepared)
    derived_record = {
        "schema": "paired-source-ranking-strength-derived-schedule/v1",
        "original_prepared_sha256": prepared.get("prepared_sha256"),
        "broad_schedule_sha256": canonical_sha256(prepared["schedules"]["broad"]),
        "rank4_schedule_sha256": canonical_sha256(prepared["schedules"]["broad"]),
        "only_change": "schedules.rank4 aliases schedules.broad",
    }
    derived_hash = canonical_sha256(derived_record)
    adapted_core = dict(core)
    adapted_core["pair_train"] = rank4_train.rank4_core(core["pair_train"])
    summary = coverage_stage.run_training_stage(
        output, plan, adapted_core, device, pilot_runtime, _PreparedView(prepared),
        capture_manifest_path, parent_checkpoint_path, "rank4",
    )
    if summary.get("arm") != "rank4" or summary.get("updates") != 116:
        raise Rank4StageError("frozen stage returned the wrong rank4 result")
    result = dict(summary)
    result.update({
        "schema": "paired-source-ranking-strength-training-stage-result/v1",
        "original_prepared_canonical_sha256": original_hash,
        "original_prepared_internal_sha256": prepared.get("prepared_sha256"),
        "derived_schedule_record": derived_record,
        "derived_schedule_canonical_sha256": derived_hash,
        "quality_certified": False,
        "promotion_allowed": False,
    })
    return result


run_training_stage = run_rank4_training_stage


__all__ = ["Rank4StageError", "run_rank4_training_stage", "run_training_stage"]
