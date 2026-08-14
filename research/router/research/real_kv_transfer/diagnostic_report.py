"""Pure diagnostic narrative reports for real KV-transfer replay artifacts.

The module accepts already-measured k-replay and optional oracle intervention JSON
payloads. It produces a conservative JSON summary plus a Markdown narrative. The
report never upgrades incomplete artifacts into success claims.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "kv-transfer-diagnostic-report/v1"
REPLAY_SCHEMA_VERSION = "kv-transfer-k-replay/v1"
INTERVENTION_SCHEMA_VERSION = "kv-transfer-oracle-cache-interventions/v1"
BOUNDARY_REDUCTION_TARGET = 0.80
MAX_LOCALIZED_LAYER_FRACTION = 1.0 / 3.0


Stage = dict[str, str]


def _status(payload: Mapping[str, Any]) -> str:
    return str(payload.get("status", "unknown"))


def _is_complete(payload: Mapping[str, Any]) -> bool:
    return _status(payload).lower() == "complete"


def _candidate_by_k(replay: Mapping[str, Any], k: int) -> Mapping[str, Any] | None:
    aggregate = replay.get("aggregate", replay)
    for candidate in aggregate.get("candidates", []) or []:
        if int(candidate.get("k")) == int(k):
            return candidate
    return None


def _selected_k(replay: Mapping[str, Any]) -> int | None:
    selection = replay.get("selection") or {}
    if selection.get("selected_k") is not None:
        return int(selection["selected_k"])
    if replay.get("selected_k") is not None:
        return int(replay["selected_k"])
    return None


def _baseline_k(replay: Mapping[str, Any]) -> int | None:
    aggregate = replay.get("aggregate", replay)
    if aggregate.get("baseline_k") is not None:
        return int(aggregate["baseline_k"])
    if replay.get("baseline_k") is not None:
        return int(replay["baseline_k"])
    return None


def _metric_mean(candidate: Mapping[str, Any], metric: str) -> float | None:
    if candidate.get("primary_metric") == metric and candidate.get("primary_mean") is not None:
        return float(candidate["primary_mean"])
    metrics = candidate.get("metrics") or {}
    value = metrics.get(metric)
    if isinstance(value, Mapping) and value.get("mean") is not None:
        return float(value["mean"])
    if candidate.get(metric) is not None:
        return float(candidate[metric])
    return None


def _replay_summary(replay: Mapping[str, Any]) -> dict[str, Any]:
    selected = _selected_k(replay)
    baseline = _baseline_k(replay)
    selected_candidate = _candidate_by_k(replay, selected) if selected is not None else None
    baseline_candidate = _candidate_by_k(replay, baseline) if baseline is not None else None
    selected_mean = _metric_mean(selected_candidate, "multistep_kl") if selected_candidate else None
    baseline_mean = _metric_mean(baseline_candidate, "multistep_kl") if baseline_candidate else None
    paired_delta = None
    if selected_candidate is not None and selected_candidate.get("paired_delta_to_baseline_mean") is not None:
        paired_delta = float(selected_candidate["paired_delta_to_baseline_mean"])
    elif selected_mean is not None and baseline_mean is not None:
        paired_delta = selected_mean - baseline_mean
    return {
        "status": _status(replay),
        "complete": _is_complete(replay),
        "selected_k": selected,
        "baseline_k": baseline,
        "primary_metric": "multistep_kl",
        "selected_multistep_kl_mean": selected_mean,
        "baseline_multistep_kl_mean": baseline_mean,
        "paired_delta_to_baseline_mean": paired_delta,
        "sample_count": (replay.get("aggregate") or replay).get("sample_count"),
    }


def _explicit_layer_count(spec: Mapping[str, Any]) -> int | None:
    for key in ("oracle_replaced_layer_count", "replaced_layer_count", "layer_count"):
        if spec.get(key) is not None:
            return int(spec[key])
    metrics = spec.get("mean_metrics") or spec.get("metrics") or {}
    if metrics.get("oracle_replaced_layer_count") is not None:
        return int(metrics["oracle_replaced_layer_count"])
    return None


def _spec_layer_count(spec: Mapping[str, Any]) -> int | None:
    explicit = _explicit_layer_count(spec)
    if explicit is not None:
        return explicit
    spec_id = str(spec.get("spec_id", ""))
    match = re.search(r"(?:^|:)layer(\d+)(?::|$)", spec_id)
    if match is None:
        return None
    layer = int(match.group(1))
    if spec_id.startswith("bottom_up:"):
        return layer + 1
    if spec_id.startswith("top_down:"):
        return None
    return 1


def _spec_metric(spec: Mapping[str, Any], metric: str = "boundary_kl") -> float | None:
    metrics = spec.get("mean_metrics") or spec.get("metrics") or {}
    if metrics.get(metric) is None:
        return None
    return float(metrics[metric])


def _intervention_specs(interventions: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    aggregate = interventions.get("aggregate") or interventions
    return list(aggregate.get("specs") or [])


def _explicit_baseline(interventions: Mapping[str, Any]) -> Mapping[str, Any] | None:
    aggregate = interventions.get("aggregate") or interventions
    explicit_id = (
        interventions.get("mapped_baseline_spec_id")
        or interventions.get("baseline_spec_id")
        or aggregate.get("mapped_baseline_spec_id")
        or aggregate.get("baseline_spec_id")
    )
    specs = _intervention_specs(interventions)
    if explicit_id is not None:
        for spec in specs:
            if spec.get("spec_id") == explicit_id:
                return spec
    for spec in specs:
        spec_id = str(spec.get("spec_id", "")).lower()
        if spec_id in {"mapped", "baseline", "mapped_baseline", "mapped:baseline"}:
            return spec
    baseline = interventions.get("mapped_baseline") or aggregate.get("mapped_baseline") or interventions.get("baseline") or aggregate.get("baseline")
    return baseline if isinstance(baseline, Mapping) else None


def _target_layer_count(interventions: Mapping[str, Any]) -> int | None:
    counts = [
        count
        for spec in _intervention_specs(interventions)
        if (count := _spec_layer_count(spec)) is not None
    ]
    return max(counts) if counts else None


def _minimal_oracle_count(
    interventions: Mapping[str, Any], baseline_kl: float | None, target_layer_count: int | None
) -> dict[str, Any] | None:
    if baseline_kl is None or baseline_kl <= 0:
        return None
    target_kl = baseline_kl * (1.0 - BOUNDARY_REDUCTION_TARGET)
    localized_limit = (
        max(1, math.floor(target_layer_count * MAX_LOCALIZED_LAYER_FRACTION))
        if target_layer_count is not None
        else None
    )
    eligible = []
    for spec in _intervention_specs(interventions):
        spec_id = str(spec.get("spec_id", ""))
        kl = _spec_metric(spec)
        count = _spec_layer_count(spec)
        if kl is None or count is None:
            continue
        reduction = (baseline_kl - kl) / baseline_kl
        if reduction >= BOUNDARY_REDUCTION_TARGET:
            eligible.append({"spec_id": spec_id, "oracle_replaced_layer_count": count, "boundary_kl": kl, "boundary_kl_reduction": reduction})
    if not eligible:
        return {
            "target_boundary_kl": target_kl,
            "found": False,
            "localized_layer_limit": localized_limit,
            "within_localized_budget": False,
        }
    result = sorted(
        eligible,
        key=lambda item: (
            item["oracle_replaced_layer_count"],
            item["boundary_kl"],
            item["spec_id"],
        ),
    )[0]
    count = int(result["oracle_replaced_layer_count"])
    return dict(
        result,
        found=True,
        target_boundary_kl=target_kl,
        localized_layer_limit=localized_limit,
        within_localized_budget=localized_limit is not None and count <= localized_limit,
    )


def _selection_fix_supported(replay_summary: Mapping[str, Any]) -> bool:
    if not replay_summary.get("complete"):
        return False
    selected = replay_summary.get("selected_k")
    baseline = replay_summary.get("baseline_k")
    delta = replay_summary.get("paired_delta_to_baseline_mean")
    return selected is not None and baseline is not None and int(selected) != int(baseline) and delta is not None and float(delta) < 0


def _recommend_branch(replay_summary: Mapping[str, Any], intervention_summary: Mapping[str, Any] | None) -> str:
    if not replay_summary.get("complete"):
        return "undetermined"
    if intervention_summary is None or not intervention_summary.get("complete") or intervention_summary.get("mapped_baseline_boundary_kl") is None:
        return "intervention_pending"
    minimal = intervention_summary.get("minimal_80pct_boundary_kl_reduction")
    if (
        isinstance(minimal, Mapping)
        and minimal.get("found")
        and minimal.get("within_localized_budget")
    ):
        return "localized_target_anchor"
    if _selection_fix_supported(replay_summary):
        return "selection_fix"
    return "diffuse_representation"


def _intervention_summary(interventions: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if interventions is None:
        return None
    baseline = _explicit_baseline(interventions)
    baseline_kl = _spec_metric(baseline) if baseline is not None else None
    target_layer_count = _target_layer_count(interventions)
    minimal = _minimal_oracle_count(interventions, baseline_kl, target_layer_count)
    return {
        "status": _status(interventions),
        "complete": _is_complete(interventions),
        "mapped_baseline_spec_id": baseline.get("spec_id") if baseline is not None else None,
        "mapped_baseline_boundary_kl": baseline_kl,
        "target_layer_count": target_layer_count,
        "minimal_80pct_boundary_kl_reduction": minimal,
    }


def build_diagnostic_report(replay: Mapping[str, Any], interventions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a deterministic JSON diagnostic narrative from measured artifacts."""

    replay_summary = _replay_summary(replay)
    intervention_summary = _intervention_summary(interventions)
    branch = _recommend_branch(replay_summary, intervention_summary)
    stages: list[Stage] = [
        {
            "name": "artifact_readiness",
            "hypothesis": "A diagnostic narrative can only make claims backed by completed measured artifacts.",
            "observation": f"Replay status is {replay_summary['status']!r}; intervention status is {intervention_summary['status']!r}." if intervention_summary else f"Replay status is {replay_summary['status']!r}; no intervention artifact was supplied.",
            "decision": "Proceed with completed-measurement claims only." if replay_summary["complete"] else "Do not claim success; replay measurements are incomplete or missing status=complete.",
        },
        {
            "name": "k_replay_selection",
            "hypothesis": "Selected k should improve paired multistep KL against the explicit replay baseline.",
            "observation": _replay_observation(replay_summary),
            "decision": _replay_decision(replay_summary),
        },
    ]
    if intervention_summary is not None:
        stages.append(
            {
                "name": "oracle_intervention_localization",
                "hypothesis": "If errors are localized, replacing a small number of target layers with oracle KV should reduce boundary KL by at least 80% relative to the mapped baseline.",
                "observation": _intervention_observation(intervention_summary),
                "decision": _intervention_decision(intervention_summary),
            }
        )
    stages.append(
        {
            "name": "recommended_branch",
            "hypothesis": "The next research branch should follow the first unresolved failure mode.",
            "observation": f"Replay and intervention summaries route to {branch}.",
            "decision": branch,
        }
    )
    return {"schema_version": SCHEMA_VERSION, "replay": replay_summary, "interventions": intervention_summary, "recommended_branch": branch, "stages": stages}


def _replay_observation(summary: Mapping[str, Any]) -> str:
    return (
        f"Selected k={summary.get('selected_k')} is compared to baseline k={summary.get('baseline_k')} with paired multistep KL aggregate: "
        f"selected mean={summary.get('selected_multistep_kl_mean')}, baseline mean={summary.get('baseline_multistep_kl_mean')}, paired delta={summary.get('paired_delta_to_baseline_mean')}."
    )


def _replay_decision(summary: Mapping[str, Any]) -> str:
    if not summary.get("complete"):
        return "Treat replay as incomplete and do not claim selected-k success."
    delta = summary.get("paired_delta_to_baseline_mean")
    if delta is None:
        return "Replay is complete, but paired multistep KL comparison is unavailable; do not claim improvement."
    return "Selected k improves paired multistep KL over baseline and differs from baseline, supporting a selection_fix branch." if _selection_fix_supported(summary) else "Replay does not support selection_fix; selected k is unchanged, non-improving, or lacks a paired multistep KL improvement."


def _intervention_observation(summary: Mapping[str, Any]) -> str:
    minimal = summary.get("minimal_80pct_boundary_kl_reduction")
    return (
        f"Mapped baseline spec={summary.get('mapped_baseline_spec_id')} boundary_kl={summary.get('mapped_baseline_boundary_kl')}; "
        f"minimal 80% boundary-KL reduction result={minimal}."
    )


def _intervention_decision(summary: Mapping[str, Any]) -> str:
    if not summary.get("complete"):
        return "Treat interventions as incomplete and route conservatively without localization or diffuse-representation claims."
    if summary.get("mapped_baseline_boundary_kl") is None:
        return "No explicit mapped baseline was present; route conservatively without localization or diffuse-representation claims."
    minimal = summary.get("minimal_80pct_boundary_kl_reduction") or {}
    if minimal.get("found") and minimal.get("within_localized_budget"):
        return f"Localized target anchor candidate: {minimal.get('oracle_replaced_layer_count')} oracle-replaced layer(s) reach at least 80% boundary-KL reduction."
    if minimal.get("found"):
        return (
            f"The first 80% boundary-KL recovery needs {minimal.get('oracle_replaced_layer_count')} "
            f"layers, above the predeclared localized budget of {minimal.get('localized_layer_limit')}; "
            "evidence favors diffuse representation or non-local error."
        )
    return "No measured intervention reaches 80% boundary-KL reduction; evidence favors diffuse representation or non-local error."


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# KV Transfer Diagnostic Narrative", "", f"Schema: `{report['schema_version']}`", "", f"Recommended branch: `{report['recommended_branch']}`", ""]
    for index, stage in enumerate(report["stages"], start=1):
        lines.extend([f"## {index}. {stage['name']}", "", f"- Hypothesis: {stage['hypothesis']}", f"- Observation: {stage['observation']}", f"- Decision: {stage['decision']}", ""])
    return "\n".join(lines).rstrip() + "\n"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-json", type=Path, required=True)
    parser.add_argument("--intervention-json", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args(argv)

    report = build_diagnostic_report(
        _load_json(args.replay_json),
        _load_json(args.intervention_json) if args.intervention_json else None,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
