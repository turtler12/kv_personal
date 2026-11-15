"""Build a publication-ready, offline quality report from Wasian runner outputs."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCORE_TYPES = {"exact", "numeric", "contains_all", "language_zh", "nonempty"}
DEFAULT_EXAMPLE_IDS = ("bi-translate", "hist-compare", "code-trace")


@dataclass(frozen=True)
class ArmRun:
    """Normalized answers and metadata for one named benchmark arm."""

    name: str
    model_name: str
    answers: Mapping[str, str]


@dataclass(frozen=True)
class InputSpec:
    """One displayed benchmark arm and the result field to read from its JSON."""

    path: Path
    field: str


def _normalized_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _direct_answer(value: str) -> str:
    """Return the first answer line after completed thinking blocks and template markers."""
    without_thought = re.sub(r"<think>.*?</think>", "\n", value, flags=re.DOTALL)
    if "<think>" in without_thought:
        without_thought = without_thought.split("<think>", 1)[0]
    for line in without_thought.splitlines():
        candidate = line.strip()
        if candidate and candidate.casefold() not in {"assistant", "user"} and not candidate.startswith("<"):
            return candidate
    return ""


def load_prompts(path: Path) -> list[dict[str, Any]]:
    """Load and validate the publication prompt manifest."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("prompts JSON must be a non-empty list")
    seen: set[str] = set()
    for prompt in payload:
        if not isinstance(prompt, dict):
            raise ValueError(  # noqa: TRY004 - malformed manifest data is a value error
                "each prompt must be an object"
            )
        missing = {"id", "category", "prompt", "scoring"} - prompt.keys()
        if missing:
            raise ValueError(f"prompt is missing fields: {sorted(missing)}")
        prompt_id = prompt["id"]
        if not isinstance(prompt_id, str) or not prompt_id or prompt_id in seen:
            raise ValueError(f"invalid or duplicate prompt id: {prompt_id!r}")
        seen.add(prompt_id)
        scoring = prompt["scoring"]
        if not isinstance(scoring, dict) or scoring.get("type") not in SCORE_TYPES:
            raise ValueError(f"prompt {prompt_id!r} has invalid scoring")
    return payload


def _model_name(payload: Mapping[str, Any], arm: str) -> str:
    direct = payload.get("model_name")
    if isinstance(direct, str) and direct:
        return direct
    if arm == "source_native":
        source = payload.get("source", {})
        if isinstance(source, dict):
            return str(
                source.get("name") or source.get("hf_id") or "unknown source model"
            )
    receiver = payload.get("receiver", {})
    if isinstance(receiver, dict):
        return str(
            receiver.get("name") or receiver.get("hf_id") or "unknown receiver model"
        )
    return "unknown model"


def _answer_from_row(row: Mapping[str, Any], arm: str) -> str:
    candidate: Any
    if arm in row:
        candidate = row[arm]
    elif "answer" in row:
        candidate = row["answer"]
    elif "text" in row:
        candidate = row["text"]
    else:
        raise ValueError(f"result row has no {arm!r}, 'answer', or 'text' field")
    if isinstance(candidate, dict):
        candidate = candidate.get("text")
    if not isinstance(candidate, str):
        raise ValueError(  # noqa: TRY004 - malformed persisted result data is a value error
            f"decoded answer for arm {arm!r} must be a string"
        )
    return candidate


def load_benchmark_files(
    inputs: Mapping[str, Path | InputSpec], prompts: Sequence[Mapping[str, Any]]
) -> dict[str, ArmRun]:
    """Load runner-style JSON files supplied as ``display_name -> path/spec``."""
    if not inputs:
        raise ValueError("at least one input arm is required")
    by_text = {str(prompt["prompt"]): str(prompt["id"]) for prompt in prompts}
    prompt_ids = {str(prompt["id"]) for prompt in prompts}
    runs: dict[str, ArmRun] = {}
    for arm, raw_spec in inputs.items():
        if not arm or arm in runs:
            raise ValueError(f"invalid or duplicate arm name: {arm!r}")
        spec = raw_spec if isinstance(raw_spec, InputSpec) else InputSpec(raw_spec, arm)
        path = spec.path
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(
            payload.get("results"), list
        ):
            raise ValueError(  # noqa: TRY004 - malformed persisted result data is a value error
                f"{path} is not a runner-style JSON object with results"
            )
        answers: dict[str, str] = {}
        for row in payload["results"]:
            if not isinstance(row, dict):
                raise ValueError(  # noqa: TRY004 - malformed persisted result data is a value error
                    f"{path} contains a non-object result row"
                )
            prompt_id = row.get("prompt_id") or row.get("id")
            if prompt_id is None:
                prompt_id = by_text.get(str(row.get("prompt", "")))
            if prompt_id not in prompt_ids:
                raise ValueError(f"cannot match result row to a prompt id in {path}")
            if prompt_id in answers:
                raise ValueError(f"duplicate result for prompt {prompt_id!r} in {path}")
            answers[str(prompt_id)] = _answer_from_row(row, spec.field)
        runs[arm] = ArmRun(arm, _model_name(payload, arm), answers)
    return runs


def score_answer(answer: str, scoring: Mapping[str, Any]) -> float:
    """Return a deterministic score in [0, 1] for one decoded answer."""
    score_type = scoring.get("type")
    if score_type == "exact":
        expected = str(scoring["value"])
        return float(_normalized_text(_direct_answer(answer)) == _normalized_text(expected))
    if score_type == "numeric":
        match = re.search(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", answer.replace(",", "")
        )
        if match is None:
            return 0.0
        actual = float(match.group())
        expected = float(scoring["value"])
        tolerance = float(scoring.get("tolerance", 1e-9))
        return float(math.isclose(actual, expected, rel_tol=0.0, abs_tol=tolerance))
    if score_type == "contains_all":
        haystack = _normalized_text(answer)
        values = scoring.get("values")
        if not isinstance(values, list) or not values:
            raise ValueError("contains_all requires a non-empty values list")
        return float(all(_normalized_text(str(value)) in haystack for value in values))
    if score_type == "language_zh":
        cjk_count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", answer))
        minimum = int(scoring.get("min_chars", 4))
        return float(cjk_count >= minimum)
    if score_type == "nonempty":
        return float(bool(answer.strip()))
    raise ValueError(f"unknown scoring type: {score_type!r}")


def aggregate_scores(
    prompts: Sequence[Mapping[str, Any]], runs: Mapping[str, ArmRun]
) -> dict[str, dict[str, Any]]:
    """Calculate Quality Index, per-category scores, and counts for every arm."""
    summary: dict[str, dict[str, Any]] = {}
    for arm, run in runs.items():
        category_values: dict[str, list[float]] = defaultdict(list)
        scored: list[float] = []
        details: dict[str, float] = {}
        for prompt in prompts:
            prompt_id = str(prompt["id"])
            if prompt_id not in run.answers:
                continue
            value = score_answer(run.answers[prompt_id], prompt["scoring"])
            scored.append(value)
            details[prompt_id] = value * 100.0
            category_values[str(prompt["category"])].append(value)
        summary[arm] = {
            "model_name": run.model_name,
            "quality_index": 100.0 * sum(scored) / len(scored) if scored else 0.0,
            "categories": {
                category: 100.0 * sum(values) / len(values)
                for category, values in sorted(category_values.items())
            },
            "count": len(scored),
            "expected_count": len(prompts),
            "prompt_scores": details,
        }
    return summary


def select_examples(
    prompts: Sequence[Mapping[str, Any]],
    runs: Mapping[str, ArmRun],
    example_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Select exactly three report examples in the explicitly requested order."""
    if len(example_ids) != 3 or len(set(example_ids)) != 3:
        raise ValueError("exactly three distinct example prompt ids are required")
    by_id = {str(prompt["id"]): prompt for prompt in prompts}
    examples: list[dict[str, Any]] = []
    for prompt_id in example_ids:
        if prompt_id not in by_id:
            raise ValueError(f"unknown example prompt id: {prompt_id!r}")
        missing = [arm for arm, run in runs.items() if prompt_id not in run.answers]
        if missing:
            raise ValueError(f"example {prompt_id!r} is missing from arms: {missing}")
        examples.append(
            {
                "prompt": by_id[prompt_id],
                "answers": {arm: run.answers[prompt_id] for arm, run in runs.items()},
            }
        )
    return examples


def render_chart(
    summary: Mapping[str, Mapping[str, Any]], output_stem: Path, title: str
) -> tuple[Path, Path]:
    """Render a labeled dark-background grouped horizontal chart as PNG and SVG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    arms = list(summary)
    categories = sorted(
        {key for values in summary.values() for key in values["categories"]}
    )
    labels = ["Quality Index", *categories]
    height = max(4.8, 1.05 * len(labels) + 1.8)
    fig, ax = plt.subplots(figsize=(12, height), facecolor="#0b1020")
    ax.set_facecolor("#0b1020")
    y = np.arange(len(labels), dtype=float)
    group_height = 0.72
    bar_height = group_height / max(len(arms), 1)
    colors = ["#61dafb", "#ffb454", "#9be564", "#d49cff", "#ff6b8a"]
    for index, arm in enumerate(arms):
        values = [float(summary[arm]["quality_index"])] + [
            float(summary[arm]["categories"].get(category, 0.0))
            for category in categories
        ]
        offset = (index - (len(arms) - 1) / 2) * bar_height
        bars = ax.barh(
            y + offset,
            values,
            height=bar_height * 0.88,
            label=f"{arm.replace('_', ' ').title()} (n={summary[arm]['count']})",
            color=colors[index % len(colors)],
        )
        ax.bar_label(
            bars,
            labels=[f"{value:.1f}" for value in values],
            padding=4,
            color="#f5f7ff",
            fontsize=9,
        )
    ax.set_yticks(y, labels=labels, color="#f5f7ff")
    ax.invert_yaxis()
    ax.set_xlim(0, 106)
    ax.set_xlabel("Score (0–100; higher is better)", color="#c9d1e6")
    ax.set_title(
        title, color="#ffffff", fontsize=18, fontweight="bold", loc="left", pad=18
    )
    ax.grid(axis="x", color="#536078", alpha=0.28, linewidth=0.8)
    ax.tick_params(axis="x", colors="#c9d1e6")
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=min(len(arms), 4),
        frameon=False,
        fontsize=9,
        borderaxespad=0.0,
    )
    for text in legend.get_texts():
        text.set_color("#e6e9f2")
    fig.text(
        0.01,
        0.01,
        "Accessible data labels show every plotted value. Scores use deterministic references from the prompt manifest.",
        color="#98a2b8",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_stem.with_suffix(".png")
    svg_path = output_stem.with_suffix(".svg")
    fig.savefig(png_path, dpi=220, facecolor=fig.get_facecolor(), bbox_inches="tight")
    fig.savefig(
        svg_path,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        metadata={"Title": title},
    )
    plt.close(fig)
    return png_path, svg_path


def _fenced(value: str) -> str:
    fence = "```"
    while fence in value:
        fence += "`"
    return f"{fence}text\n{value}\n{fence}"


def render_markdown_report(
    *,
    title: str,
    prompts: Sequence[Mapping[str, Any]],
    runs: Mapping[str, ArmRun],
    summary: Mapping[str, Mapping[str, Any]],
    example_ids: Sequence[str],
    chart_png_name: str,
) -> str:
    """Create the publication Markdown, preserving decoded answers verbatim."""
    examples = select_examples(prompts, runs, example_ids)
    lines = [
        f"# {title}",
        "",
        f"![{title} benchmark scores]({chart_png_name})",
        "",
        "## Results",
        "",
    ]
    lines.append("| Arm | Model | Quality Index | Scored prompts |")
    lines.append("|---|---|---:|---:|")
    for arm, values in summary.items():
        lines.append(
            f"| {arm} | {values['model_name']} | {values['quality_index']:.1f} | "
            f"{values['count']}/{values['expected_count']} |"
        )
    lines.extend(["", "### Category scores", ""])
    categories = sorted(
        {key for values in summary.values() for key in values["categories"]}
    )
    lines.append("| Arm | " + " | ".join(categories) + " |")
    lines.append("|---|" + "---:|" * len(categories))
    for arm, values in summary.items():
        rendered = [
            f"{values['categories'].get(category, 0.0):.1f}" for category in categories
        ]
        lines.append(f"| {arm} | " + " | ".join(rendered) + " |")
    lines.extend(["", "## Three selected Q&A examples", ""])
    for number, example in enumerate(examples, 1):
        prompt = example["prompt"]
        lines.extend(
            [
                f"### {number}. `{prompt['id']}`",
                "",
                "**Prompt**",
                "",
                _fenced(str(prompt["prompt"])),
                "",
            ]
        )
        for arm, answer in example["answers"].items():
            score = summary[arm]["prompt_scores"][prompt["id"]]
            lines.extend(
                [
                    f"**{arm} · {runs[arm].model_name} · deterministic score {score:.0f}/100**",
                    "",
                    _fenced(answer),
                    "",
                ]
            )
    lines.extend(
        [
            "## Method and limitations",
            "",
            "- The Quality Index is the unweighted mean of deterministic 0/100 prompt scores. Category scores use the same rule within each category.",
            "- Reference checks measure constrained correctness and instruction following, not style, originality, calibration, or comprehensive factuality.",
            "- `language_zh` checks only for a minimum number of CJK characters. `contains_all` checks normalized substrings and does not judge context.",
            "- Missing answers are excluded from an arm's mean and disclosed by the scored-prompt count, so compare arms with unequal counts cautiously.",
            "- Answers are reproduced exactly as decoded by the runner. This offline report performs no network calls or model inference.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_inputs(values: Sequence[str]) -> dict[str, InputSpec]:
    parsed: dict[str, InputSpec] = {}
    for value in values:
        arm, separator, raw_path = value.partition("=")
        if not separator or not arm or not raw_path or arm in parsed:
            raise ValueError(
                f"--input must be unique ARM=PATH or ARM=PATH::FIELD entries, got {value!r}"
            )
        path_text, field_separator, field = raw_path.rpartition("::")
        if not field_separator:
            path_text, field = raw_path, arm
        if not path_text or not field:
            raise ValueError(f"--input has an empty path or field: {value!r}")
        parsed[arm] = InputSpec(Path(path_text), field)
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="ARM=PATH[::FIELD]",
        help=(
            "runner-style JSON for an arm; optionally read FIELD while displaying ARM "
            "(for example refined_map=run.json::mapped_prefix)"
        ),
    )
    parser.add_argument(
        "--prompts-json", type=Path, required=True, help="publication prompt manifest"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="directory for report.md and chart files",
    )
    parser.add_argument(
        "--title", default="Wasian Cache Transfer Publication Benchmark"
    )
    parser.add_argument(
        "--example-id",
        action="append",
        dest="example_ids",
        help="explicit report example prompt id; provide exactly three (defaults to the suite's three featured ids)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        prompts = load_prompts(args.prompts_json)
        runs = load_benchmark_files(_parse_inputs(args.input), prompts)
        summary = aggregate_scores(prompts, runs)
        example_ids = tuple(args.example_ids or DEFAULT_EXAMPLE_IDS)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        render_chart(summary, args.output_dir / "quality_scores", args.title)
        report = render_markdown_report(
            title=args.title,
            prompts=prompts,
            runs=runs,
            summary=summary,
            example_ids=example_ids,
            chart_png_name="quality_scores.png",
        )
        (args.output_dir / "report.md").write_text(report, encoding="utf-8")
        (args.output_dir / "metrics.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
