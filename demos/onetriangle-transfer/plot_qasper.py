#!/usr/bin/env python3
"""Validate, plot, and report a completed frozen QASPER evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import qasper_data  # noqa: E402


ARMS = ("source_native", "target_native", "mapped")
ARM_LABELS = {
    "source_native": "Native 8B",
    "target_native": "Native 32B",
    "mapped": "V4 8B → 32B",
}
ARM_COLORS = {
    "source_native": "#6f6f6f",
    "target_native": "#176b43",
    "mapped": "#111111",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _same_float(left: Any, right: Any, *, label: str) -> None:
    try:
        valid = math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-12)
    except (TypeError, ValueError):
        valid = False
    _require(valid, f"stored {label} differs from independently recomputed value")


def _expected_questions(
    selection: Mapping[str, Any],
) -> dict[tuple[str, str], tuple[Mapping[str, Any], Mapping[str, Any]]]:
    return {
        (paper["paper_id"], question["question_id"]): (paper, question)
        for paper in selection["papers"]
        for question in paper["questions"]
    }


def _validate_stored_score(row: Mapping[str, Any]) -> dict[str, Any]:
    recomputed = qasper_data.score_prediction(row["prediction"], row["references"])
    stored = row.get("score")
    _require(isinstance(stored, dict), "QASPER row is missing its stored score")
    _same_float(stored.get("answer_f1"), recomputed["answer_f1"], label="Answer F1")
    _require(
        stored.get("normalized_exact") == recomputed["normalized_exact"],
        "stored normalized exact score differs from recomputation",
    )
    for key in ("chosen_reference_index", "chosen_reference_type"):
        _require(
            stored.get(key) == recomputed[key],
            f"stored {key} differs from recomputation",
        )
    stored_references = stored.get("reference_scores")
    _require(
        isinstance(stored_references, list)
        and len(stored_references) == len(recomputed["reference_scores"]),
        "stored per-reference score coverage differs from recomputation",
    )
    for index, (observed, expected) in enumerate(
        zip(stored_references, recomputed["reference_scores"], strict=True)
    ):
        for key in ("text", "type", "exact"):
            _require(
                observed.get(key) == expected[key],
                f"stored reference {index} {key} differs from recomputation",
            )
        _same_float(observed.get("f1"), expected["f1"], label=f"reference {index} F1")
    return recomputed


def _validate_exact_coverage(
    artifact: Mapping[str, Any], selection: Mapping[str, Any]
) -> list[dict[str, Any]]:
    rows = artifact.get("rows")
    _require(isinstance(rows, list), "QASPER artifact rows must be a list")
    questions = _expected_questions(selection)
    expected = {
        (paper_id, question_id, arm)
        for paper_id, question_id in questions
        for arm in ARMS
    }
    keys = [
        (row.get("paper_id"), row.get("question_id"), row.get("arm")) for row in rows
    ]
    observed = set(keys)
    _require(
        len(keys) == len(observed), "QASPER artifact contains duplicate case-arm rows"
    )
    _require(
        observed == expected,
        f"QASPER paired coverage mismatch: missing={sorted(expected - observed)!r}, "
        f"extra={sorted(observed - expected)!r}",
    )
    coverage = artifact.get("coverage") or {}
    _require(coverage.get("complete") is True, "stored QASPER coverage is not complete")
    for key, value in (
        ("expected_case_arms", len(expected)),
        ("observed_case_arms", len(expected)),
        ("unique_observed_case_arms", len(expected)),
    ):
        _require(
            coverage.get(key) == value, f"stored coverage field {key} is inconsistent"
        )
    for key in ("missing_case_arms", "extra_case_arms"):
        _require(coverage.get(key) == [], f"stored coverage field {key} is not empty")
    _require(coverage.get("duplicate_case_arms") == 0, "stored coverage has duplicates")

    preparations = artifact.get("preparations")
    _require(isinstance(preparations, list), "QASPER preparations must be a list")
    expected_papers = {paper["paper_id"] for paper in selection["papers"]}
    preparation_ids = [item.get("paper_id") for item in preparations]
    _require(
        len(preparation_ids) == len(set(preparation_ids)),
        "QASPER preparations contain duplicate papers",
    )
    _require(
        set(preparation_ids) == expected_papers, "QASPER preparation coverage differs"
    )
    paper_by_id = {paper["paper_id"]: paper for paper in selection["papers"]}
    for preparation in preparations:
        paper = paper_by_id[preparation["paper_id"]]
        _require(
            preparation.get("context_sha256") == paper["context_sha256"],
            "preparation context hash differs from frozen selection",
        )
        _require(
            preparation.get("prefix_token_sha256") == paper["prefix_token_sha256"],
            "preparation token hash differs from frozen selection",
        )
        transfer = preparation.get("mapped_transfer") or {}
        _require(
            transfer.get("target_prefill_tokens") == 0
            and transfer.get("target_forward_lengths") == [],
            "mapped preparation lacks zero-target-prefix evidence",
        )
        _require(
            (transfer.get("mapper") or {}).get("sha256") == qasper_data.MAPPER_SHA256,
            "mapped preparation uses a different mapper",
        )

    validated: list[dict[str, Any]] = []
    for row in rows:
        paper, question = questions[(row["paper_id"], row["question_id"])]
        _require(row.get("question") == question["question"], "row question changed")
        _require(row.get("query") == question["query"], "row query changed")
        _require(
            row.get("references") == question["references"], "row references changed"
        )
        _require(
            row.get("context_sha256") == paper["context_sha256"],
            "row context hash changed",
        )
        _require(
            row.get("prefix_tokens") == paper["prefix_tokens"],
            "row context token count changed",
        )
        _require(
            row.get("frozen_query_token_sha256") == question["query_token_sha256"]
            and row.get("frozen_suffix_token_sha256")
            == question["suffix_token_sha256"],
            "row frozen suffix evidence changed",
        )
        _require(isinstance(row.get("prediction"), str), "row prediction is not text")
        score = _validate_stored_score(row)
        decode = row.get("decode") or {}
        finish_reason = decode.get("finish_reason")
        _require(
            row.get("eos") is (finish_reason == "eos")
            and row.get("truncated") is (finish_reason == "length"),
            "stored EOS/truncation flags differ from raw decode",
        )
        for field in (
            "arm_prefill_ms",
            "transfer_ms",
            "receiver_first_token_ms",
            "full_first_token_ms",
            "full_answer_ms",
        ):
            value = row.get(field)
            _require(
                isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                f"row has invalid {field}",
            )
        _same_float(
            row["full_first_token_ms"],
            row["arm_prefill_ms"] + row["transfer_ms"] + row["receiver_first_token_ms"],
            label="full first-token timing",
        )
        _same_float(
            row["full_answer_ms"],
            row["arm_prefill_ms"] + row["transfer_ms"] + decode["decode_ms"],
            label="full answer timing",
        )
        validated.append({**row, "recomputed_score": score})
    return validated


def _arm_metrics(rows: list[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    metrics = {}
    for arm in ARMS:
        items = grouped[arm]
        _require(items, f"QASPER artifact has no {arm} rows")
        metrics[arm] = {
            "questions": len(items),
            "answer_f1": statistics.fmean(
                item["recomputed_score"]["answer_f1"] for item in items
            ),
            "normalized_exact": statistics.fmean(
                item["recomputed_score"]["normalized_exact"] for item in items
            ),
            "eos_rate": statistics.fmean(bool(item["eos"]) for item in items),
            "truncated": sum(bool(item["truncated"]) for item in items),
            "median_full_first_token_ms": statistics.median(
                item["full_first_token_ms"] for item in items
            ),
            "median_full_answer_ms": statistics.median(
                item["full_answer_ms"] for item in items
            ),
        }
    return metrics


def _validate_summary(
    artifact: Mapping[str, Any], metrics: Mapping[str, Mapping[str, Any]]
) -> None:
    arms = (artifact.get("summary") or {}).get("arms") or []
    stored = {item.get("arm"): item for item in arms}
    _require(set(stored) == set(ARMS), "stored QASPER summary arm coverage differs")
    for arm in ARMS:
        expected = metrics[arm]
        observed = stored[arm]
        _require(
            observed.get("questions") == expected["questions"], "summary count differs"
        )
        for key in (
            "answer_f1",
            "normalized_exact",
            "eos_rate",
            "median_full_first_token_ms",
            "median_full_answer_ms",
        ):
            _same_float(observed.get(key), expected[key], label=f"summary {arm} {key}")
        _require(
            observed.get("truncated") == expected["truncated"],
            f"stored summary {arm} truncation count differs",
        )


def validate(
    artifact_path: Path, selection_path: Path, receipt_path: Path
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    artifact = json.loads(artifact_path.read_text())
    selection = json.loads(selection_path.read_text())
    receipt = qasper_data.validate_selection_receipt(selection_path, receipt_path)
    qasper_data.validate_frozen_selection(
        selection,
        expected_semantic_sha256=qasper_data.EXPECTED_SELECTION_SEMANTIC_SHA256,
    )
    _require(artifact.get("status") == "complete", "QASPER artifact is not complete")
    _require(artifact.get("evaluable") is True, "QASPER artifact is not evaluable")
    provenance = artifact.get("provenance") or {}
    _require(
        provenance.get("selection_receipt") == receipt,
        "evaluation does not embed the frozen selection receipt",
    )
    _require(
        provenance.get("selection_semantic_sha256")
        == selection["selection_semantic_sha256"]
        and provenance.get("selection_file_sha256") == _sha256(selection_path),
        "evaluation selection identity differs from the frozen files",
    )
    _require(
        provenance.get("dataset_revision") == qasper_data.DATASET_REVISION
        and provenance.get("mapper_sha256") == qasper_data.MAPPER_SHA256,
        "evaluation dataset or mapper pin differs",
    )
    _require(
        provenance.get("test_split_accessed") is False
        and provenance.get("thinking") is False,
        "evaluation violates the frozen split or decoding contract",
    )
    rows = _validate_exact_coverage(artifact, selection)
    metrics = _arm_metrics(rows)
    _validate_summary(artifact, metrics)
    return artifact, selection, rows, metrics


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig: Any, output_dir: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_quality(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    values = [100 * metrics[arm]["answer_f1"] for arm in ARMS]
    bars = ax.bar(
        [ARM_LABELS[arm] for arm in ARMS],
        values,
        color=[ARM_COLORS[arm] for arm in ARMS],
        width=0.62,
    )
    ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=4)
    ax.set_ylabel("Answer F1 (%)")
    ax.set_ylim(0, max(100, max(values) * 1.18 if values else 100))
    ax.set_title("Frozen QASPER baseline · official Answer F1")
    ax.text(
        0,
        -0.18,
        "32 fixed validation questions; max normalized token F1 over human references.",
        transform=ax.transAxes,
        color="#555555",
        fontsize=9,
    )
    _save(fig, output_dir, "qasper-answer-f1")


def _paired(rows: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for row in rows:
        grouped[(row["paper_id"], row["question_id"])][row["arm"]] = row
    result = []
    for key, arms in sorted(grouped.items()):
        _require(set(arms) == set(ARMS), f"paired row coverage differs for {key!r}")
        result.append(
            {
                "paper_id": key[0],
                "question_id": key[1],
                "prefix_tokens": arms["mapped"]["prefix_tokens"],
                "source_f1": arms["source_native"]["recomputed_score"]["answer_f1"],
                "target_f1": arms["target_native"]["recomputed_score"]["answer_f1"],
                "mapped_f1": arms["mapped"]["recomputed_score"]["answer_f1"],
                "arms": arms,
            }
        )
    return result


def plot_paired(cases: list[Mapping[str, Any]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    target = [100 * case["target_f1"] for case in cases]
    mapped = [100 * case["mapped_f1"] for case in cases]
    lengths = [case["prefix_tokens"] for case in cases]
    scatter = axes[0].scatter(
        target,
        mapped,
        c=lengths,
        cmap="viridis",
        edgecolor="black",
        linewidth=0.35,
        alpha=0.85,
    )
    axes[0].plot([0, 100], [0, 100], color="#777777", linestyle="--", linewidth=1)
    axes[0].set(
        xlim=(-3, 103),
        ylim=(-3, 103),
        xlabel="Native 32B F1 (%)",
        ylabel="V4 mapped F1 (%)",
    )
    axes[0].set_title("Paired question scores")
    fig.colorbar(scatter, ax=axes[0], label="Paper prefix tokens")

    deltas = [100 * (case["mapped_f1"] - case["target_f1"]) for case in cases]
    axes[1].axhline(0, color="#777777", linestyle="--", linewidth=1)
    axes[1].scatter(lengths, deltas, color="#111111", alpha=0.8, s=32)
    axes[1].set_xlabel("Paper prefix tokens")
    axes[1].set_ylabel("Mapped − native 32B F1 (points)")
    axes[1].set_title("Per-question retained or lost quality")
    _save(fig, output_dir, "qasper-paired-quality")


def plot_completion(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    labels = [ARM_LABELS[arm] for arm in ARMS]
    colors = [ARM_COLORS[arm] for arm in ARMS]
    eos = [100 * metrics[arm]["eos_rate"] for arm in ARMS]
    truncations = [metrics[arm]["truncated"] for arm in ARMS]
    eos_bars = axes[0].bar(labels, eos, color=colors, width=0.62)
    axes[0].bar_label(eos_bars, labels=[f"{value:.1f}%" for value in eos], padding=3)
    axes[0].set(ylabel="EOS rate (%)", ylim=(0, 108), title="Generation completion")
    truncation_bars = axes[1].bar(labels, truncations, color=colors, width=0.62)
    axes[1].bar_label(truncation_bars, padding=3)
    axes[1].set(ylabel="Questions", title="1,024-token truncations")
    axes[1].set_ylim(0, max(1, max(truncations) * 1.25 + 0.5))
    _save(fig, output_dir, "qasper-completion")


def plot_timing(metrics: Mapping[str, Mapping[str, Any]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    values = [metrics[arm]["median_full_first_token_ms"] for arm in ARMS]
    bars = ax.bar(
        [ARM_LABELS[arm] for arm in ARMS],
        values,
        color=[ARM_COLORS[arm] for arm in ARMS],
        width=0.62,
    )
    ax.bar_label(bars, labels=[f"{value:.0f} ms" for value in values], padding=4)
    ax.set_ylabel("Median additive first-token time (ms)")
    ax.set_title("Descriptive co-host timing · no comparative speed claim")
    ax.text(
        0,
        -0.19,
        "Includes arm prefill + transfer + receiver first token; excludes HTTP, loading, and scheduling.",
        transform=ax.transAxes,
        color="#555555",
        fontsize=9,
    )
    _save(fig, output_dir, "qasper-first-token-timing")


def _clip(text: str, limit: int = 700) -> str:
    cleaned = text.replace("```", "` ` `").strip()
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _example_block(case: Mapping[str, Any]) -> str:
    arms = case["arms"]
    references = " | ".join(item["text"] for item in arms["mapped"]["references"])
    return "\n".join(
        (
            f"#### `{case['question_id']}` · {case['prefix_tokens']:,} prefix tokens",
            "",
            f"Question: {_clip(arms['mapped']['question'], 500)}",
            "",
            f"Human references: {_clip(references)}",
            "",
            f"- Native 8B · {100 * case['source_f1']:.1f} F1: {_clip(arms['source_native']['prediction'])}",
            f"- Native 32B · {100 * case['target_f1']:.1f} F1: {_clip(arms['target_native']['prediction'])}",
            f"- V4 mapped · {100 * case['mapped_f1']:.1f} F1: {_clip(arms['mapped']['prediction'])}",
        )
    )


def _decision(metrics: Mapping[str, Mapping[str, Any]]) -> tuple[str, str]:
    source = metrics["source_native"]["answer_f1"]
    target = metrics["target_native"]["answer_f1"]
    mapped = metrics["mapped"]["answer_f1"]
    headroom = target - source
    target_gap = target - mapped
    if headroom < 0.05:
        return (
            "stop-no-headroom",
            "Native 32B does not exceed native 8B by the preregistered 5 F1 points, so this probe cannot establish a useful larger-model transfer target.",
        )
    if mapped <= source:
        return (
            "stop-no-transfer-utility",
            "The frozen mapped path does not beat native 8B on this real-QA probe. It is not useful as a QASPER handoff in its current form.",
        )
    if target_gap > 0.03:
        return (
            "repair-target-established",
            "The frozen mapped path improves over native 8B but remains more than 3 F1 points behind native 32B. It does not yet preserve enough receiver quality for a useful QASPER handoff.",
        )
    return (
        "diagnostic-within-native-gap",
        "The frozen mapped path is within the preregistered 3 F1-point native-32B gap on this diagnostic. This supports further measurement, not a product or broad-generalization claim.",
    )


def write_report(
    artifact_path: Path,
    selection_path: Path,
    receipt_path: Path,
    selection: Mapping[str, Any],
    metrics: Mapping[str, Mapping[str, Any]],
    cases: list[Mapping[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    source = metrics["source_native"]["answer_f1"]
    target = metrics["target_native"]["answer_f1"]
    mapped = metrics["mapped"]["answer_f1"]
    headroom = target - source
    mapped_gain = mapped - source
    target_gap = target - mapped
    retained = mapped_gain / headroom if headroom >= 0.05 else None
    status, decision = _decision(metrics)
    losses = sorted(
        (case for case in cases if case["target_f1"] > case["mapped_f1"]),
        key=lambda case: (
            -(case["target_f1"] - case["mapped_f1"]),
            case["paper_id"],
            case["question_id"],
        ),
    )[:3]
    gains = sorted(
        (case for case in cases if case["mapped_f1"] > case["source_f1"]),
        key=lambda case: (
            -(case["mapped_f1"] - case["source_f1"]),
            case["paper_id"],
            case["question_id"],
        ),
    )[:3]
    provenance = selection["provenance"]
    result = {
        "schema": "onetriangle.qasper-report.v1",
        "decision": {"status": status, "text": decision},
        "metrics": metrics,
        "comparisons": {
            "native_32b_minus_native_8b_f1_points": 100 * headroom,
            "mapped_minus_native_8b_f1_points": 100 * mapped_gain,
            "native_32b_minus_mapped_f1_points": 100 * target_gap,
            "fraction_of_native_headroom_retained": retained,
        },
        "deterministic_examples": {
            "largest_native_32b_over_mapped": [case["question_id"] for case in losses],
            "largest_mapped_over_native_8b": [case["question_id"] for case in gains],
            "ranking_tiebreak": "descending F1 difference, then paper_id, then question_id",
        },
        "input_hashes": {
            "evaluation_sha256": _sha256(artifact_path),
            "selection_sha256": _sha256(selection_path),
            "receipt_sha256": _sha256(receipt_path),
        },
    }
    (output_dir / "qasper-report.json").write_text(json.dumps(result, indent=2) + "\n")

    retained_text = "undefined because native receiver headroom failed the 5-point gate"
    if retained is not None:
        retained_text = f"{100 * retained:.1f}%"
    lines = [
        "# Frozen QASPER generalization result",
        "",
        f"**Decision: `{status}`.** {decision}",
        "",
        "## Answer quality",
        "",
        "| Arm | Answer F1 | Normalized exact | EOS | Truncated | Questions |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        item = metrics[arm]
        lines.append(
            f"| {ARM_LABELS[arm]} | {100 * item['answer_f1']:.1f} | "
            f"{100 * item['normalized_exact']:.1f}% | {100 * item['eos_rate']:.1f}% | "
            f"{item['truncated']} | {item['questions']} |"
        )
    lines.extend(
        [
            "",
            f"Native larger-model headroom is **{100 * headroom:+.1f} F1 points** (32B minus 8B). "
            f"The mapped path changes 8B by **{100 * mapped_gain:+.1f} points** and sits "
            f"**{100 * target_gap:+.1f} points below native 32B**. The mapped path retains "
            f"**{retained_text}** of the observed native headroom.",
            "",
            "![Answer F1](qasper-answer-f1.png)",
            "",
            "![Paired quality](qasper-paired-quality.png)",
            "",
            "## Completion and descriptive timing",
            "",
            "![EOS and truncation](qasper-completion.png)",
            "",
            "![First-token timing](qasper-first-token-timing.png)",
            "",
            "First-token values add each arm's measured prefill, transfer, and receiver first-token stages. They exclude HTTP transport, model loading, and cross-process scheduling. All arms ran sequentially on a shared host and receiver GPUs, so these values support **no comparative speed claim**.",
            "",
            "## Deterministically selected examples",
            "",
            "Examples are selected only after validation by descending paired F1 difference, with `paper_id` and `question_id` as stable tie-breakers. They are not hand-picked.",
            "",
            "### Largest native-32B advantages over mapped",
            "",
        ]
    )
    if losses:
        for case in losses:
            lines.extend((_example_block(case), ""))
    else:
        lines.extend(("No question had higher native-32B F1 than mapped F1.", ""))
    lines.extend(("### Largest mapped advantages over native 8B", ""))
    if gains:
        for case in gains:
            lines.extend((_example_block(case), ""))
    else:
        lines.extend(("No question had higher mapped F1 than native-8B F1.", ""))
    lines.extend(
        [
            "## Integrity and provenance",
            "",
            f"- Dataset: `{qasper_data.DATASET_ID}@{provenance['dataset_revision']}` validation split; QASPER test was not accessed.",
            f"- Official scorer: [{provenance['official_scorer_revision']}]({provenance['official_scorer_url']}); scorer file SHA-256 `{provenance['official_scorer_file']['sha256']}`.",
            f"- Native 8B: `{provenance['source_model_id']}@{provenance['source_model_revision']}`.",
            f"- Native/mapped receiver: `{provenance['target_model_id']}@{provenance['target_model_revision']}`.",
            f"- Frozen mapper SHA-256: `{provenance['mapper_sha256']}`.",
            f"- Frozen selection semantic SHA-256: `{selection['selection_semantic_sha256']}`.",
            f"- Evaluation file SHA-256: `{_sha256(artifact_path)}`.",
            f"- Exact paired coverage: `{len(cases)} questions × 3 arms`; all raw predictions were independently rescored before plotting.",
            "",
            "## Limits",
            "",
            "This is a 32-question frozen validation diagnostic, not product acceptance or a broad language-quality result. The V4 translator was trained on synthetic QA supervision while native 8B was not, so any mapped gain over unadapted 8B cannot by itself be attributed to the larger receiver. Answer F1 is computed for every output regardless of EOS; EOS and truncation are reported separately.",
        ]
    )
    (output_dir / "QASPER-RESULTS.md").write_text("\n".join(lines) + "\n")
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    artifact_path = Path(args.input)
    selection_path = Path(args.selection)
    receipt_path = Path(args.selection_receipt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        output_dir / f"{stem}.{suffix}"
        for stem in (
            "qasper-answer-f1",
            "qasper-paired-quality",
            "qasper-completion",
            "qasper-first-token-timing",
        )
        for suffix in ("png", "svg")
    ] + [output_dir / "qasper-report.json", output_dir / "QASPER-RESULTS.md"]
    existing = [path.name for path in outputs if path.exists()]
    if existing:
        raise ValueError(f"refusing to overwrite existing QASPER reports: {existing}")
    artifact, selection, rows, metrics = validate(
        artifact_path, selection_path, receipt_path
    )
    _style()
    cases = _paired(rows)
    plot_quality(metrics, output_dir)
    plot_paired(cases, output_dir)
    plot_completion(metrics, output_dir)
    plot_timing(metrics, output_dir)
    report = write_report(
        artifact_path,
        selection_path,
        receipt_path,
        selection,
        metrics,
        cases,
        output_dir,
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "evaluable": artifact["evaluable"],
                "report": str((output_dir / "QASPER-RESULTS.md").resolve()),
                "decision": report["decision"],
            },
            sort_keys=True,
        )
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Completed qasper-probe JSON")
    parser.add_argument(
        "--selection", required=True, help="Frozen QASPER selection JSON"
    )
    parser.add_argument(
        "--selection-receipt", required=True, help="Pinned selection receipt JSON"
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
