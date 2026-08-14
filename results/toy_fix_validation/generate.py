from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from router.research.kv_transfer import (  # noqa: E402
    ToyConfig,
    ToyDecoder,
    _nrmse,
    _prompts,
    fit_cache_maps,
    map_cache,
)


def load_diagnostics() -> Any:
    path = ROOT / "results" / "toy_layer_divergence_analysis" / "generate.py"
    spec = importlib.util.spec_from_file_location("toy_layer_diagnostics_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load diagnostics from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


DIAGNOSTICS = load_diagnostics()
DEFAULT_OUT = Path(__file__).resolve().parent
SEEDS = tuple(range(17, 27))
PERTURBATION = 0.12
TRAIN_PROMPTS = 192
TEST_PROMPTS = 48
VARIANT_ORDER = (
    "raw source",
    "mapped",
    "recompute through L2",
    "recompute through L3",
    "full target",
)
COLORS = {
    "raw source": "#e76f51",
    "mapped": "#2a9d8f",
    "recompute through L2": "#4ea8de",
    "recompute through L3": "#4361ee",
    "full target": "#334e68",
}


def evaluate_seed(seed: int) -> list[dict[str, float | int | str]]:
    config = ToyConfig()
    source = ToyDecoder.random(config, seed=seed)
    target = source.perturbed(seed=seed + 1, scale=PERTURBATION, shared_layers=1)
    rng = np.random.default_rng(seed + 2)
    train = _prompts(rng, TRAIN_PROMPTS, config.vocab_size)
    test = _prompts(rng, TEST_PROMPTS, config.vocab_size)
    source_train = [source.forward(prompt)[1] for prompt in train]
    target_train = [target.forward(prompt)[1] for prompt in train]
    maps = fit_cache_maps(source_train, target_train)

    errors = {name: [] for name in VARIANT_ORDER}
    agreements = {name: [] for name in VARIANT_ORDER}
    for prompt in test:
        prefix = prompt[:-1]
        token = prompt[-1]
        source_traces, source_cache = DIAGNOSTICS.trace_forward(source, prefix)
        _target_traces, target_cache = DIAGNOSTICS.trace_forward(target, prefix)
        mapped = map_cache(source_cache, maps)
        l2 = DIAGNOSTICS.recompute_target_cache_through(
            target,
            source_traces[0].output,
            mapped,
            start_layer=1,
            through_cache_layer=2,
        )
        l3 = DIAGNOSTICS.recompute_target_cache_through(
            target,
            source_traces[0].output,
            mapped,
            start_layer=1,
            through_cache_layer=3,
        )
        caches = {
            "raw source": source_cache,
            "mapped": mapped,
            "recompute through L2": l2,
            "recompute through L3": l3,
            "full target": target_cache,
        }
        expected = target.forward(prompt)[0][-1]
        expected_token = int(np.argmax(expected))
        for name, cache in caches.items():
            logits = target.decode_token(token, cache)
            errors[name].append(_nrmse(logits, expected))
            agreements[name].append(float(np.argmax(logits) == expected_token))

    return [
        {
            "seed": seed,
            "variant": name,
            "logit_error": float(np.mean(errors[name])),
            "top1_agreement": float(np.mean(agreements[name])),
        }
        for name in VARIANT_ORDER
    ]


def main(output_dir: Path = DEFAULT_OUT) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [row for seed in SEEDS for row in evaluate_seed(seed)]
    with (output_dir / "fix_validation_by_seed.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    aggregate: list[dict[str, float | int | str]] = []
    for name in VARIANT_ORDER:
        selected = [row for row in rows if row["variant"] == name]
        logit = np.asarray([float(row["logit_error"]) for row in selected])
        top1 = np.asarray([float(row["top1_agreement"]) for row in selected])
        aggregate.append(
            {
                "variant": name,
                "seeds": len(selected),
                "mean_logit_error": float(logit.mean()),
                "min_logit_error": float(logit.min()),
                "max_logit_error": float(logit.max()),
                "mean_top1_agreement": float(top1.mean()),
                "min_top1_agreement": float(top1.min()),
                "max_top1_agreement": float(top1.max()),
            }
        )
    by_seed = {(int(row["seed"]), str(row["variant"])): row for row in rows}
    l2_reductions = [
        1
        - float(by_seed[(seed, "recompute through L2")]["logit_error"])
        / float(by_seed[(seed, "mapped")]["logit_error"])
        for seed in SEEDS
    ]
    l3_reductions = [
        1
        - float(by_seed[(seed, "recompute through L3")]["logit_error"])
        / float(by_seed[(seed, "mapped")]["logit_error"])
        for seed in SEEDS
    ]
    summary = {
        "protocol": {
            "seeds": list(SEEDS),
            "perturbation": PERTURBATION,
            "train_prompts_per_seed": TRAIN_PROMPTS,
            "test_prompts_per_seed": TEST_PROMPTS,
        },
        "aggregate": aggregate,
        "fix_effect": {
            "l2_mean_logit_reduction": float(np.mean(l2_reductions)),
            "l2_improved_seeds": int(sum(value > 0 for value in l2_reductions)),
            "l3_mean_logit_reduction": float(np.mean(l3_reductions)),
            "l3_improved_seeds": int(sum(value > 0 for value in l3_reductions)),
        },
    }
    (output_dir / "fix_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["svg.hashsalt"] = "toy-fix-validation-v1"
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(
        "Selective Target-Cache Recompute: 10-Seed Validation",
        fontsize=20,
        weight="bold",
    )

    ax = axes[0, 0]
    for name in VARIANT_ORDER[:-1]:
        values = [
            100 * float(by_seed[(seed, name)]["top1_agreement"]) for seed in SEEDS
        ]
        ax.plot(
            SEEDS, values, marker="o", linewidth=2.2, color=COLORS[name], label=name
        )
    ax.set_title("A. Target-token agreement by seed", loc="left", weight="bold")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Top-1 agreement (%) ↑")
    ax.set_ylim(60, 102)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for name in VARIANT_ORDER[:-1]:
        values = [100 * float(by_seed[(seed, name)]["logit_error"]) for seed in SEEDS]
        ax.plot(
            SEEDS, values, marker="o", linewidth=2.2, color=COLORS[name], label=name
        )
    ax.set_title("B. Continuous target-logit error by seed", loc="left", weight="bold")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Relative L2 error (%) ↓")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 0]
    names = list(VARIANT_ORDER[:-1])
    means = []
    lows = []
    highs = []
    for name in names:
        values = np.asarray(
            [100 * float(by_seed[(seed, name)]["logit_error"]) for seed in SEEDS]
        )
        means.append(values.mean())
        lows.append(values.mean() - values.min())
        highs.append(values.max() - values.mean())
    x = np.arange(len(names))
    ax.bar(
        x,
        means,
        color=[COLORS[name] for name in names],
        yerr=np.asarray([lows, highs]),
        capsize=5,
    )
    ax.set_title("C. Mean error and ten-seed range", loc="left", weight="bold")
    ax.set_ylabel("Target-logit relative L2 error (%) ↓")
    ax.set_xticks(x, ["raw", "mapped", "L2 anchor", "L3 anchor"])
    for index, value in enumerate(means):
        ax.text(
            index,
            value + highs[index] + 0.3,
            f"{value:.2f}%",
            ha="center",
            weight="bold",
        )

    ax = axes[1, 1]
    reductions = [100 * np.asarray(l2_reductions), 100 * np.asarray(l3_reductions)]
    boxes = ax.boxplot(
        reductions, tick_labels=["L2 anchor", "L3 anchor"], patch_artist=True
    )
    for patch, color in zip(
        boxes["boxes"],
        [COLORS["recompute through L2"], COLORS["recompute through L3"]],
        strict=True,
    ):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    ax.axhline(0, color="#333333", linewidth=1)
    ax.set_title("D. Improvement over mapping on every seed", loc="left", weight="bold")
    ax.set_ylabel("Logit-error reduction (%) ↑")
    ax.text(
        0.02,
        0.96,
        f"L2 improved {summary['fix_effect']['l2_improved_seeds']}/10 seeds\n"
        f"L3 improved {summary['fix_effect']['l3_improved_seeds']}/10 seeds",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
    )

    fig.text(
        0.5,
        0.002,
        "Each seed: 192 training prompts + 48 disjoint held-out prompts, α=0.12. Anchors use actual target-prefix computation from the exact shared layer-0 boundary.",
        ha="center",
        fontsize=9,
        color="#52616b",
    )
    fig.savefig(output_dir / "fix_validation.png", dpi=200, bbox_inches="tight")
    fig.savefig(
        output_dir / "fix_validation.svg",
        dpi=200,
        bbox_inches="tight",
        metadata={"Date": None},
    )
    plt.close(fig)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    main(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
