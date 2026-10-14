"""Verify and plot the completed K/V substitution experiment, offline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from dense_ladder.registry import TRAIN_EDGES


ARMS = ("native", "mapped", "mapped_k_native_v", "native_k_mapped_v")
LABELS = ("Native K + V", "Both translated", "Only K translated", "Only V translated")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap_indices(tasks, *, iterations=10000, seed=20261009):
    """Resample questions within tasks; reuse indices across all directions."""
    rng = np.random.default_rng(seed)
    tasks = np.asarray(tasks)
    return np.concatenate([rng.choice(np.flatnonzero(tasks == task),
        size=(iterations, sum(tasks == task)), replace=True) for task in sorted(set(tasks))], axis=1)


def paired_interval(differences, indices):
    differences = np.asarray(differences, dtype=float)
    low, high = np.quantile(differences[indices].mean(axis=1) * 100, [0.025, 0.975])
    return [float(low), float(high)]


def load_verified(root):
    root = Path(root)
    complete = json.loads((root / "complete.json").read_text())
    if complete["pairs"] != 10 or complete["examples_per_pair"] != 128:
        raise ValueError("experiment is incomplete")
    all_rows = []
    identities = None
    for source, target in TRAIN_EDGES:
        name = f"{source}-to-{target}.jsonl"
        path = root / name
        if digest(path) != complete["artifacts_sha256"][name]:
            raise ValueError(f"row artifact hash mismatch: {name}")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        if len(rows) != 128 or len({row["id"] for row in rows}) != 128:
            raise ValueError("incorrect or duplicated held-out sample")
        rows.sort(key=lambda row: (row["task"], row["id"]))
        current = [(row["task"], row["id"], row["gold"]) for row in rows]
        if identities is None:
            identities = current
        elif current != identities:
            raise ValueError("directions have different held-out examples")
        receipt = json.loads((root / f"{source}-to-{target}-provenance.json").read_text())
        for row in rows:
            if row["source"] != source or row["target"] != target:
                raise ValueError("pair identity mismatch")
            if row["checkpoint_sha256"] != receipt["checkpoint_sha256"]:
                raise ValueError("checkpoint SHA mismatch")
            if set(row["arms"]) != set(ARMS):
                raise ValueError("missing or extra experimental arms")
            for result in row["arms"].values():
                if result["correct"] != (result["prediction"] == row["gold"]):
                    raise ValueError("incorrect accuracy label")
                if not all(np.isfinite(v) for v in result["candidate_logprobs"].values()):
                    raise ValueError("nonfinite choice scores")
        all_rows.append(rows)
    return all_rows


def report(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = load_verified(root)
    tasks = [row["task"] for row in rows[0]]
    indices = bootstrap_indices(tasks)
    correct = np.asarray([[[row["arms"][arm]["correct"] for row in edge]
                           for arm in ARMS] for edge in rows], dtype=float)
    accuracies = correct.mean(axis=2) * 100
    records = []
    for edge_index, (source, target) in enumerate(TRAIN_EDGES):
        edge = correct[edge_index]
        # Positive means isolated value errors cause more accuracy loss than key errors.
        difference = edge[2] - edge[3]
        records.append(dict(source=source, target=target,
            **{arm + "_accuracy_pct": float(accuracies[edge_index, i]) for i, arm in enumerate(ARMS)},
            key_only_drop_pp=float((edge[0] - edge[2]).mean() * 100),
            value_only_drop_pp=float((edge[0] - edge[3]).mean() * 100),
            key_repair_gain_pp=float((edge[3] - edge[1]).mean() * 100),
            value_repair_gain_pp=float((edge[2] - edge[1]).mean() * 100),
            value_minus_key_harm_pp=float(difference.mean() * 100),
            value_minus_key_harm_ci95=paired_interval(difference, indices),
            **{arm + "_mean_choice_kl": float(np.mean([
                row["arms"][arm]["choice_kl_from_native"] for row in rows[edge_index]])) for arm in ARMS},
            **{arm + "_mean_gold_choice_nll": float(np.mean([
                row["arms"][arm]["gold_choice_nll"] for row in rows[edge_index]])) for arm in ARMS}))
    difference = (correct[:, 2, :] - correct[:, 3, :]).mean(axis=0)
    replay = {arm: dict(prediction_mismatches=sum(
            not row["replay"][arm]["prediction_matches"] for edge in rows for row in edge),
        max_absolute_logprob_delta=max(row["replay"][arm]["max_absolute_logprob_delta"]
            for edge in rows for row in edge)) for arm in ("native", "mapped")}
    summary = dict(schema="dense-kv-oracle-ablation-report.v1", pairs=10, unique_questions=128,
        examples_per_task={task: tasks.count(task) for task in sorted(set(tasks))},
        arm_mean_accuracy_pct=dict(zip(ARMS, accuracies.mean(axis=0).tolist())),
        value_minus_key_harm_pp=float(difference.mean() * 100),
        value_minus_key_harm_ci95=paired_interval(difference, indices),
        values_worse_directions=sum(record["value_minus_key_harm_pp"] > 0 for record in records),
        keys_worse_directions=sum(record["value_minus_key_harm_pp"] < 0 for record in records),
        ties=sum(record["value_minus_key_harm_pp"] == 0 for record in records),
        inference_scope="Fixed ten pilot adapters; question uncertainty, not model/training-seed uncertainty.",
        ci_method="10,000 paired task-stratified question bootstrap draws; shared IDs clustered across directions.",
        replay=replay, directions=records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output / "directions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    task_rows = []
    for edge_index, (source, target) in enumerate(TRAIN_EDGES):
        for task in sorted(set(tasks)):
            mask = np.asarray(tasks) == task
            task_rows.append(dict(source=source, target=target, task=task, n=int(mask.sum()),
                **{arm + "_accuracy_pct": float(correct[edge_index, i, mask].mean() * 100)
                   for i, arm in enumerate(ARMS)}))
    with (output / "per-task.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=task_rows[0].keys())
        writer.writeheader()
        writer.writerows(task_rows)
    render(accuracies, records, summary, output)
    print(json.dumps({k: v for k, v in summary.items() if k != "directions"}, indent=2))
    return summary


def render(accuracies, records, summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 7.5),
        gridspec_kw={"width_ratios": [1.12, 1]})
    figure.subplots_adjust(left=.09, right=.985, bottom=.17, top=.83, wspace=.07)
    figure.suptitle("Which part of our Qwen cache translation hurts accuracy?",
                   fontsize=18, weight="bold", y=.99)
    y = np.arange(10)
    colors = ("#555b65", "#9c55b8", "#2879b9", "#da7930")
    for index, (label, color) in enumerate(zip(LABELS, colors)):
        left.scatter(accuracies[:, index], y + (index - 1.5) * .16, color=color,
                     s=42, label=label, zorder=3)
    left.set(yticks=y, yticklabels=[f"{s[1:]}B → {t[1:]}B" for s, t in TRAIN_EDGES],
             xlabel="Held-out accuracy (%)", xlim=(0, 100), title="Four cache conditions, identical questions")
    left.invert_yaxis()
    left.grid(axis="x", alpha=.2)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .945),
                  ncol=4, frameon=False, fontsize=10)
    differences = np.asarray([r["value_minus_key_harm_pp"] for r in records])
    bounds = np.asarray([r["value_minus_key_harm_ci95"] for r in records])
    right.axvline(0, color="#777", linewidth=1)
    right.errorbar(differences, y, xerr=[differences - bounds[:, 0], bounds[:, 1] - differences],
                   fmt="o", color="#283b4b", capsize=3, markersize=5)
    for index, value in enumerate(differences):
        right.annotate(f"{value:+.1f}", (value, index), xytext=(0, 9),
                       textcoords="offset points", ha="center", fontsize=9)
    right.set(yticks=y, yticklabels=[], xlabel="Accuracy with only K translated − only V translated (pp)",
              title="← Keys hurt more                Values hurt more →")
    right.invert_yaxis()
    right.set_ylim(left.get_ylim())
    right.grid(axis="x", alpha=.2)
    effect = summary["value_minus_key_harm_pp"]
    low, high = summary["value_minus_key_harm_ci95"]
    footer = (f"Ten frozen pilot adapters · 128 questions each (32 per task) · 256 + 32 training updates\n"
              f"Equal-direction mean difference: {effect:+.1f} pp [95% CI {low:+.1f}, {high:+.1f}]. "
              "Native components are oracle substitutions; K/V interactions remain possible.")
    figure.text(.5, .025, footer, fontsize=10, ha="center")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "kv-ablation.png", dpi=180)
    figure.savefig(output / "kv-ablation.svg")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report(args.run, args.output)
