"""Fresh, symmetric TRAIN endpoint diagnostic for rank1 and rank4 adapters."""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence


class EndpointDiagnosticError(RuntimeError):
    """Endpoint diagnostic inventory, replay, or numerical evidence changed."""


def _measure_endpoint(
    torch: Any,
    base: Any,
    bridge: Any,
    adapter: Any,
    pairs: Sequence[Any],
    role: str,
) -> list[dict[str, Any]]:
    rows = []
    with torch.no_grad():
        for pair in pairs:
            for matching, crossed in (
                (pair.original, pair.counterfactual),
                (pair.counterfactual, pair.original),
            ):
                matching_before = base._source_snapshot(bridge, matching.source)
                crossed_before = base._source_snapshot(bridge, crossed.source)
                teacher = bridge.teacher(matching)
                own = bridge.map_source(adapter, matching.source, matching.alignment)
                other = bridge.map_source(adapter, crossed.source, crossed.alignment)
                inputs = matching.suffix_ids + matching.gold_ids[:-1]
                own_logits = base._logits(bridge.forward_cached_training(
                    bridge.ids(inputs), own.cache, len(matching.gold_ids),
                    f"endpoint:{role}:{pair.case_id}:{matching.name}:own",
                )).float()
                crossed_logits = base._logits(bridge.forward_cached_training(
                    bridge.ids(inputs), other.cache, len(matching.gold_ids),
                    f"endpoint:{role}:{pair.case_id}:{matching.name}:crossed",
                )).float()
                expected_shape = (1, len(matching.gold_ids))
                labels = bridge.ids(matching.gold_ids)
                if (
                    tuple(own_logits.shape[:-1]) != expected_shape
                    or tuple(crossed_logits.shape) != tuple(own_logits.shape)
                    or tuple(teacher.logits.shape) != tuple(own_logits.shape)
                    or tuple(labels.shape) not in {(len(matching.gold_ids),), expected_shape}
                    or not bool(torch.isfinite(own_logits).all())
                    or not bool(torch.isfinite(crossed_logits).all())
                    or not bool(torch.isfinite(teacher.logits).all())
                ):
                    raise EndpointDiagnosticError(
                        "endpoint teacher, labels, or recipient logits changed shape or finiteness"
                    )
                _, own_nll, crossed_nll = base.token_normalized_ranking_loss(
                    torch, own_logits, crossed_logits, labels
                )
                teacher_kl = torch.nn.functional.kl_div(
                    own_logits.log_softmax(-1), teacher.logits.float().softmax(-1),
                    reduction="batchmean",
                ) / len(matching.gold_ids)
                values = [float(own_nll), float(crossed_nll), float(teacher_kl)]
                if (
                    any(not math.isfinite(value) for value in values)
                    or base._source_snapshot(bridge, matching.source) != matching_before
                    or base._source_snapshot(bridge, crossed.source) != crossed_before
                ):
                    raise EndpointDiagnosticError("endpoint diagnostic became nonfinite")
                rows.append({
                    "checkpoint_role": role, "case_id": pair.case_id,
                    "category": pair.category, "variant": matching.name,
                    "answer_tokens_including_eos": len(matching.gold_ids),
                    "own_nll": values[0], "crossed_nll": values[1],
                    "margin": values[1] - values[0], "teacher_kl": values[2],
                })
    return rows


def _replay_rank1(
    measured: Sequence[Mapping[str, Any]],
    frozen: Sequence[Mapping[str, Any]],
    tolerance: float,
) -> None:
    index = {(row.get("case_id"), row.get("variant")): row for row in frozen}
    measured_index = {(row.get("case_id"), row.get("variant")): row for row in measured}
    if len(frozen) != 58 or len(index) != 58 or len(measured) != 58 or len(measured_index) != 58:
        raise EndpointDiagnosticError("rank1 replay inventory changed")
    for row in measured:
        reference = index.get((row["case_id"], row["variant"]))
        names = ("own_nll", "crossed_nll", "margin")
        if (
            reference is None
            or reference.get("category") != row.get("category")
            or reference.get("answer_tokens_including_eos")
            != row.get("answer_tokens_including_eos")
            or any(not math.isfinite(float(reference[name])) for name in names)
            or any(abs(float(row[name]) - float(reference[name])) > tolerance for name in names)
        ):
            raise EndpointDiagnosticError("rank1 endpoint replay exceeded tolerance")


def run_endpoint_diagnostic(
    torch: Any,
    base: Any,
    bridge: Any,
    pairs: Sequence[Any],
    *,
    load_adapter: Callable[[str], Any],
    rank1_margin_rows: Sequence[Mapping[str, Any]],
    parameter_manifest: Callable[[Any], Mapping[str, Any]],
    frozen_manifest: Callable[[], Mapping[str, Any]],
    sync: Callable[[], None],
    release_adapter: Callable[[Any], None],
    cleanup: Callable[[], Mapping[str, Any]],
    cleanup_ok: Callable[[Mapping[str, Any]], bool],
    replay_tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Measure both endpoints sequentially with 174 forwards per endpoint."""

    if replay_tolerance != 1e-5:
        raise EndpointDiagnosticError("rank1 replay tolerance changed")
    base.validate_pairs(torch, pairs)
    all_rows = []
    manifests = {}
    frozen_before = frozen_manifest()
    cleanup_record: Mapping[str, Any] | None = None
    errors: list[BaseException] = []
    try:
        for role in ("rank1", "rank4"):
            adapter = load_adapter(role)
            try:
                before = parameter_manifest(adapter)
                rows = _measure_endpoint(torch, base, bridge, adapter, pairs, role)
                sync()
                after = parameter_manifest(adapter)
                if before != after:
                    raise EndpointDiagnosticError("endpoint diagnostic mutated adapter parameters")
                if role == "rank1":
                    _replay_rank1(rows, rank1_margin_rows, replay_tolerance)
                manifests[role] = before
                all_rows.extend(rows)
            finally:
                try:
                    release_adapter(adapter)
                except BaseException as error:
                    errors.append(error)
                adapter = None
        if frozen_manifest() != frozen_before:
            raise EndpointDiagnosticError("endpoint diagnostic mutated frozen recipient parameters")
    except BaseException as error:
        errors.insert(0, error)
    finally:
        try:
            cleanup_record = cleanup()
        except BaseException as error:
            errors.append(error)
    if cleanup_record is None:
        errors.append(EndpointDiagnosticError("endpoint diagnostic cleanup produced no record"))
    else:
        try:
            if not cleanup_ok(cleanup_record):
                errors.append(EndpointDiagnosticError(
                    "endpoint diagnostic final cleanup was not strict zero"
                ))
        except BaseException as error:
            errors.append(error)
    if errors:
        detail = "; ".join(f"{type(error).__name__}: {error}" for error in errors)
        raise EndpointDiagnosticError(detail) from errors[0]
    assert cleanup_record is not None
    if len(all_rows) != 116:
        raise EndpointDiagnosticError("endpoint diagnostic row inventory changed")
    return {
        "schema": "paired-source-ranking-strength-endpoint-diagnostic/v1",
        "rows": all_rows,
        "directions_per_checkpoint": 58,
        "teacher_forwards_per_checkpoint": 58,
        "mapped_forwards_per_checkpoint": 116,
        "total_forwards_per_checkpoint": 174,
        "total_diagnostic_forwards": 348,
        "total_study_forwards_including_rank4_training": 1160,
        "parameter_manifests": manifests,
        "frozen_parameter_manifest": frozen_before,
        "final_cleanup": dict(cleanup_record),
        "rank1_replay_tolerance": replay_tolerance,
        "quality_certified": False,
        "promotion_allowed": False,
    }


__all__ = ["EndpointDiagnosticError", "run_endpoint_diagnostic"]
