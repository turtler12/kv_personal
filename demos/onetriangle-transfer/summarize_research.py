#!/usr/bin/env python3
"""Build an honest development-research summary from saved experiment files.

Usage:
    research/kv-transfer/.venv/bin/python \
      demos/onetriangle-transfer/summarize_research.py \
      results/onetriangle-qwen-studio-20261003

The command writes ``research.json`` plus PNG/SVG figures for evidence that is
actually present. Missing optional experiments are listed in JSON and their
plots are omitted. It never substitutes planned, remembered, or inferred data.
All inputs summarized here are development samples, not held-out benchmark
results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


BLUE = "#246BCE"
LIGHT_BLUE = "#8CB8F2"
BLACK = "#171A1F"
GREY = "#8B929C"
LIGHT_GREY = "#D8DCE2"


def _read(path: Path) -> Any | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _eos_count(rows: Sequence[Mapping[str, Any]]) -> int:
    return sum(int(bool(row.get("eos"))) for row in rows)


DEVELOPMENT_CONFIG = {
    "v2": {
        "dataset": "original short synthetic operational corpus v2",
        "warm_start": None,
    },
    "v3": {
        "dataset": "broader shared-distribution operational corpus v3",
        "warm_start": None,
    },
    "v4": {
        "dataset": "independent-revision operational corpus v4",
        "warm_start": {
            "from_version": "v3",
            "checkpoint_step": 320,
            "annotation": "Warm-started from the development-selected v3 step-320 mapper",
        },
    },
}


def _development_series(raw: Any, version: str, source: str) -> dict[str, Any]:
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{source} must contain a non-empty evaluation list")
    points = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"{source} evaluation rows must be objects")
        rows = item.get("rows", [])
        questions = int(item["questions"])
        correct = int(item["correct"])
        if questions <= 0 or not 0 <= correct <= questions:
            raise ValueError(f"{source} has invalid correct/questions counts")
        eos = _eos_count(rows) if isinstance(rows, list) else 0
        points.append(
            {
                "step": int(item["step"]),
                "correct": correct,
                "questions": questions,
                "documents": int(item["documents"]),
                "accuracy": correct / questions,
                "eos_count": eos,
                "eos_rate": eos / questions,
                "nll": float(item["nll"]),
                "mapper_precision": item.get("mapper_precision"),
            }
        )
    best = max(points, key=lambda point: (point["accuracy"], -point["nll"], -point["step"]))
    config = DEVELOPMENT_CONFIG[version]
    return {
        "id": f"development-{version}",
        "version": version,
        "sample_type": "development",
        "dataset": config["dataset"],
        "warm_start": config["warm_start"],
        "source": source,
        "points": points,
        "best": best,
        "native_ceiling": None,
    }


def _native_smoke(raw: Any, source: str) -> dict[str, Any] | None:
    if not isinstance(raw, list) or not raw:
        return None
    correct = sum(int(bool(row.get("correct"))) for row in raw)
    documents = len({row.get("document") for row in raw})
    return {
        "correct": correct,
        "questions": len(raw),
        "documents": documents,
        "accuracy": correct / len(raw),
        "source": source,
        "sample_type": "development smoke",
    }


def _native_evaluation(raw: Any, source: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    questions = int(raw["questions"])
    correct = int(raw["correct"])
    if questions <= 0 or not 0 <= correct <= questions:
        raise ValueError(f"{source} has invalid correct/questions counts")
    return {
        "correct": correct,
        "questions": questions,
        "documents": int(raw["documents"]),
        "accuracy": correct / questions,
        "nll": float(raw["nll"]),
        "source": source,
        "sample_type": "development",
    }


def _frozen_native_evaluation(raw: Any, source: str) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    questions = int(raw["dev_questions"])
    correct = int(raw["native_dev_correct"])
    if questions <= 0 or not 0 <= correct <= questions:
        raise ValueError(f"{source} has invalid native development counts")
    return {
        "correct": correct,
        "questions": questions,
        "documents": questions // 4,
        "accuracy": correct / questions,
        "nll": None,
        "source": source,
        "sample_type": "development",
    }


def _precision(raw: Any, source: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("arms"), dict):
        raise ValueError(f"{source} must contain an arms object")
    arms = []
    for name in ("native", "mapped_fp32", "mapped_bf16"):
        item = raw["arms"].get(name)
        if not isinstance(item, dict):
            continue
        questions = int(item["questions"])
        correct = int(item["correct"])
        arms.append(
            {
                "arm": name,
                "label": {
                    "native": "Native 32B",
                    "mapped_fp32": "Mapped FP32",
                    "mapped_bf16": "Mapped BF16",
                }[name],
                "correct": correct,
                "questions": questions,
                "accuracy": correct / questions,
                "eos_rate": float(item["eos_rate"]),
            }
        )
    metrics = raw.get("document_metrics", [])
    relative_l2 = [float(row["fp32_bf16_content_relative_l2"]) for row in metrics]
    return {
        "id": "precision-v2",
        "sample_type": "development",
        "dataset": "original short v2 corpus",
        "source": source,
        "documents": int(raw.get("documents", 0)),
        "arms": arms,
        "mean_fp32_bf16_content_relative_l2": (
            statistics.mean(relative_l2) if relative_l2 else None
        ),
        "annotation": (
            "The 16-question native exact score is format-confounded: the original "
            "short-v2 prompts often elicited correct facts inside sentences or Markdown. "
            "FP32 and BF16 mapped accuracy equality therefore does not establish quality parity."
        ),
    }


def _hybrid(raw: Any, source: str) -> dict[str, Any]:
    if not isinstance(raw, dict) or not isinstance(raw.get("rows"), list):
        raise ValueError(f"{source} must contain experiment rows")
    rows = raw["rows"]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["arm"]), []).append(row)
    arms = []
    for arm, items in grouped.items():
        layer_text = arm.rsplit("_", 1)[-1]
        try:
            layers = int(layer_text)
        except ValueError:
            continue
        correct = sum(int(bool(item.get("correct"))) for item in items)
        full_ttft = [
            float(item["setup_ms"]) + float(item["decode"]["first_token_ms"])
            for item in items
        ]
        arms.append(
            {
                "arm": arm,
                "target_prefix_layers": layers,
                "correct": correct,
                "questions": len(items),
                "accuracy": correct / len(items),
                "median_full_first_token_ms": statistics.median(full_ttft),
                "median_target_prefix_ms": statistics.median(
                    float(item["partial_receiver_prefill_ms"]) for item in items
                ),
            }
        )
    arms.sort(key=lambda item: item["target_prefix_layers"])
    return {
        "id": "hybrid-v3",
        "sample_type": "development",
        "dataset": "broader shared-distribution operational corpus v3",
        "source": source,
        "documents": int(raw.get("dev_documents", len({row.get("document_id") for row in rows}))),
        "arms": arms,
        "annotation": (
            "N>0 arms perform measured target-prefix work in N decoder layers. "
            "The chart has no error bars because this diagnostic has inadequate repeats."
        ),
    }


def build_summary(root: Path) -> dict[str, Any]:
    paths = {
        "development_v2": root / "training-v2" / "dev-evaluations.json",
        "development_v3": root / "training-v3" / "dev-evaluations.json",
        "development_v4": root / "training-v4" / "dev-evaluations.json",
        "precision_v2": root / "diagnostic-v2.json",
        "hybrid_v3": root / "hybrid-v3.json",
        "native_v3": root / "training-v3" / "native-dev.json",
        "native_v3_smoke": root / "native-v3-api-smoke.json",
        "native_v4": root / "training-v4" / "native-dev.json",
        "frozen_v4": root / "frozen-evaluation-v4.json",
    }
    missing: list[str] = []
    development = []
    for key, version in (
        ("development_v2", "v2"),
        ("development_v3", "v3"),
        ("development_v4", "v4"),
    ):
        raw = _read(paths[key])
        if raw is None:
            missing.append(str(paths[key].relative_to(root)))
        else:
            development.append(
                _development_series(raw, version, str(paths[key].relative_to(root)))
            )
    native_v3 = _native_evaluation(
        _read(paths["native_v3"]),
        str(paths["native_v3"].relative_to(root)),
    )
    native_smoke = _native_smoke(
        _read(paths["native_v3_smoke"]),
        str(paths["native_v3_smoke"].relative_to(root)),
    )
    if native_v3 is None:
        missing.append(str(paths["native_v3"].relative_to(root)))
    if native_v3 is not None or native_smoke is not None:
        for experiment in development:
            if experiment["version"] == "v3":
                experiment["native_ceiling"] = native_v3 or native_smoke
                experiment["native_smoke"] = native_smoke
    native_v4 = _native_evaluation(
        _read(paths["native_v4"]), str(paths["native_v4"].relative_to(root))
    )
    if native_v4 is None:
        native_v4 = _frozen_native_evaluation(
            _read(paths["frozen_v4"]), str(paths["frozen_v4"].relative_to(root))
        )
    if native_v4 is None:
        missing.append(str(paths["native_v4"].relative_to(root)))
        missing.append(str(paths["frozen_v4"].relative_to(root)))
    else:
        for experiment in development:
            if experiment["version"] == "v4":
                experiment["native_ceiling"] = native_v4

    precision_raw = _read(paths["precision_v2"])
    precision = None
    if precision_raw is None:
        missing.append(str(paths["precision_v2"].relative_to(root)))
    else:
        precision = _precision(
            precision_raw, str(paths["precision_v2"].relative_to(root))
        )

    hybrid_raw = _read(paths["hybrid_v3"])
    hybrid = None
    if hybrid_raw is None:
        missing.append(str(paths["hybrid_v3"].relative_to(root)))
    else:
        hybrid = _hybrid(hybrid_raw, str(paths["hybrid_v3"].relative_to(root)))

    cards = []
    for experiment in development:
        best = experiment["best"]
        cards.append(
            {
                "id": experiment["id"],
                "title": f"{experiment['version'].upper()} best development exact + EOS",
                "value": f"{best['correct']}/{best['questions']}",
                "detail": f"{100 * best['accuracy']:.1f}% at step {best['step']} · {best['documents']} documents",
                "sample_type": "development",
            }
        )
    if precision is not None:
        mapped = next((arm for arm in precision["arms"] if arm["arm"] == "mapped_bf16"), None)
        if mapped:
            cards.append(
                {
                    "id": "precision-bf16",
                    "title": "BF16 serving-map development exact + EOS",
                    "value": f"{mapped['correct']}/{mapped['questions']}",
                    "detail": "Original short-v2 prompts; native comparison is format-confounded",
                    "sample_type": "development",
                }
            )
    if hybrid is not None and hybrid["arms"]:
        best = max(hybrid["arms"], key=lambda arm: (arm["accuracy"], -arm["median_full_first_token_ms"]))
        cards.append(
            {
                "id": "hybrid-best",
                "title": "Best hybrid development quality",
                "value": f"{best['correct']}/{best['questions']}",
                "detail": f"{best['target_prefix_layers']} target prefix layers · median full TTFT {best['median_full_first_token_ms']:.1f} ms",
                "sample_type": "development",
            }
        )

    figures = []
    if development:
        figures.append({"id": "development", "title": "Development exact + EOS learning curves", "png": "development.png", "svg": "development.svg"})
    if precision is not None:
        figures.append({"id": "precision", "title": "Serving precision diagnostic", "png": "precision.png", "svg": "precision.svg"})
    if hybrid is not None and hybrid["arms"]:
        figures.append({"id": "hybrid", "title": "Hybrid quality and full first-token latency", "png": "hybrid.png", "svg": "hybrid.svg"})
    return {
        "schema": "onetriangle.research-summary.v1",
        "sample_type": "development",
        "heldout": False,
        "cards": cards,
        "figures": figures,
        "notes": [
            "All results on this page are development evidence, not held-out benchmark claims.",
            "V2, V3, and V4 use distinct development datasets; their curves are shown side by side and are not like-for-like or paired comparisons.",
            "V4 warm-starts the development-selected V3 step-320 mapper; its recorded steps are global continuation steps rather than a fresh initialization.",
            "Quality is whitespace-normalized exact response plus EOS. NLL is retained in JSON but is not the headline selection metric.",
            "Speed points are shown only with their measured quality; hybrid N>0 includes explicit target-prefix computation.",
            "No error bars are shown for diagnostics with inadequate independent repeats.",
        ],
        "experiments": {
            "development": development,
            "precision": precision,
            "hybrid": hybrid,
            "native_v3_smoke": native_smoke,
        },
        "missing_optional_inputs": missing,
    }


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": BLACK,
            "xtick.color": BLACK,
            "ytick.color": BLACK,
            "text.color": BLACK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _save(fig: Any, root: Path, name: str, caption: str) -> None:
    fig.text(0.06, 0.015, caption, fontsize=8, color="#5F6670", va="bottom", wrap=True)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(root / f"{name}.png", dpi=190, facecolor="white")
    fig.savefig(root / f"{name}.svg", facecolor="white")
    plt.close(fig)


def plot_development(root: Path, experiments: Sequence[Mapping[str, Any]]) -> None:
    if not experiments:
        return
    fig, axes = plt.subplots(1, len(experiments), figsize=(6.2 * len(experiments), 4.8), squeeze=False)
    for axis, experiment in zip(axes[0], experiments, strict=True):
        points = experiment["points"]
        axis.plot(
            [point["step"] for point in points],
            [100 * point["accuracy"] for point in points],
            color=BLUE, marker="o", linewidth=2.3, label="Mapped exact + EOS",
        )
        axis.plot(
            [point["step"] for point in points],
            [100 * point["eos_rate"] for point in points],
            color=GREY, marker=".", linewidth=1.7, label="EOS rate",
        )
        ceiling = experiment.get("native_ceiling")
        if ceiling:
            ceiling_kind = (
                "Native smoke"
                if ceiling["sample_type"] == "development smoke"
                else "Native development"
            )
            axis.axhline(
                100 * ceiling["accuracy"],
                color=BLACK,
                linestyle="--",
                linewidth=1.4,
                label=f"{ceiling_kind} {ceiling['correct']}/{ceiling['questions']}",
            )
        best = experiment["best"]
        axis.annotate(
            f"best {best['correct']}/{best['questions']}",
            (best["step"], 100 * best["accuracy"]), xytext=(7, 8), textcoords="offset points",
            color=BLUE, fontsize=9,
        )
        axis.set(
            title=f"{experiment['version'].upper()} · {experiment['dataset']}",
            xlabel=(
                "Training step (global; warm-start at 320)"
                if experiment.get("warm_start")
                else "Training step"
            ),
            ylabel="Development questions (%)",
            ylim=(0, 105),
        )
        axis.grid(axis="y", alpha=0.18)
        axis.legend(frameon=False, fontsize=8)
    _save(
        fig, root, "development",
        "Development samples only. Exact entire response + EOS is the quality curve; EOS rate is shown separately. "
        "V2, V3, and V4 use distinct development datasets, so cross-panel differences are not paired or like-for-like. "
        "V4 is a global-step continuation warm-started from the selected V3 step-320 mapper.",
    )


def plot_precision(root: Path, experiment: Mapping[str, Any] | None) -> None:
    if not experiment:
        return
    arms = experiment["arms"]
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = list(range(len(arms)))
    width = 0.35
    ax.bar([value - width / 2 for value in x], [100 * arm["accuracy"] for arm in arms],
           width, color=[BLACK, LIGHT_BLUE, BLUE][: len(arms)], label="Exact + EOS")
    ax.bar([value + width / 2 for value in x], [100 * arm["eos_rate"] for arm in arms],
           width, color=LIGHT_GREY, edgecolor=GREY, label="EOS rate")
    for index, arm in enumerate(arms):
        ax.text(index - width / 2, 100 * arm["accuracy"] + 2,
                f"{arm['correct']}/{arm['questions']}", ha="center", fontsize=9)
    ax.set(
        xticks=x,
        xticklabels=[arm["label"] for arm in arms],
        ylabel="Development questions (%)",
        ylim=(0, 108),
        title="Serving precision on the original short-v2 diagnostic",
    )
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False)
    _save(
        fig, root, "precision",
        "16 development questions across four documents. Native exact match is format-confounded because correct facts "
        "often appeared inside sentences/Markdown. FP32 and BF16 equality does not establish native-quality parity.",
    )


def plot_hybrid(root: Path, experiment: Mapping[str, Any] | None) -> None:
    if not experiment or not experiment["arms"]:
        return
    arms = experiment["arms"]
    fig, ax = plt.subplots(figsize=(8.5, 5.1))
    annotation_offsets = ((-7, -34), (-18, 12), (12, -34), (0, 12), (0, 12), (0, 12))
    for index, arm in enumerate(arms):
        native = arm["arm"].startswith("native")
        ax.scatter(
            arm["median_full_first_token_ms"], 100 * arm["accuracy"],
            s=90, color=BLACK if native else BLUE, marker="s" if native else "o", zorder=3,
        )
        ax.annotate(
            f"{arm['target_prefix_layers']} layers\n{arm['correct']}/{arm['questions']}",
            (arm["median_full_first_token_ms"], 100 * arm["accuracy"]),
            xytext=annotation_offsets[index % len(annotation_offsets)],
            textcoords="offset points",
            fontsize=8,
            ha="center",
        )
    ax.set(
        xlabel="Median full time to first token (ms)",
        ylabel="Development exact + EOS (%)",
        ylim=(0, 108),
    )
    ax.set_title("Native prefix repair added latency in this probe", pad=22)
    ax.grid(alpha=0.18)
    _save(
        fig, root, "hybrid",
        f"Development diagnostic, {experiment['documents']} documents. N>0 includes measured target-prefix work in N layers. "
        "No error bars: the experiment has inadequate independent repeats.",
    )


def run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    summary = build_summary(root)
    _style()
    experiments = summary["experiments"]
    plot_development(root, experiments["development"])
    plot_precision(root, experiments["precision"])
    plot_hybrid(root, experiments["hybrid"])
    (root / "research.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    summary = run(args.results)
    print(json.dumps({"research": str((args.results / 'research.json').resolve()),
                      "figures": [figure["png"] for figure in summary["figures"]],
                      "missing_optional_inputs": summary["missing_optional_inputs"]}, sort_keys=True))


if __name__ == "__main__":
    main()
