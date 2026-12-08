"""Complete-panel paired quality criteria, with task-stratified cluster intervals."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean

ARMS = ("small", "big", "mapped")


def summarize(manifest, rows, *, draws=10000, seed=20261208):
    expected = {(item["uid"], arm) for item in manifest["items"] for arm in ARMS}
    indexed = {(r["uid"], r["arm"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != expected:
        raise ValueError("require exactly one row per frozen UID and arm; no partial-panel claims")
    for row in rows:
        if (
            row["status"] != "ok"
            or row["score_status"] != "scored"
            or not isinstance(row["score"], (int, float))
            or not math.isfinite(row["score"])
            or not 0 <= row["score"] <= 1
        ):
            raise ValueError("require every response to have a valid final score")
    tasks = defaultdict(lambda: defaultdict(list))
    full_credit = lost = 0
    for item in manifest["items"]:
        scores = {arm: indexed[item["uid"], arm]["score"] for arm in ARMS}
        tasks[item["eval_id"]][item["doc"]].append(scores)
        if scores["big"] == 1:
            full_credit += 1
            lost += scores["mapped"] < 1
    macro = {
        arm: mean(mean(r[arm] for group in groups.values() for r in group) for groups in tasks.values()) for arm in ARMS
    }
    rng = random.Random(seed)
    gaps = []
    for _ in range(draws):
        per_task = []
        for groups in tasks.values():
            clusters = list(groups.values())
            sampled = [rng.choice(clusters) for _ in clusters]
            per_task.append(mean(r["mapped"] - r["big"] for group in sampled for r in group))
        gaps.append(100 * mean(per_task))
    gaps.sort()
    interval = [gaps[int(0.025 * draws)], gaps[min(draws - 1, int(0.975 * draws))]]
    gap = 100 * (macro["mapped"] - macro["big"])
    retained = (full_credit - lost) / full_credit if full_credit else None
    return {
        "complete": True,
        "n_per_arm": len(manifest["items"]),
        "macro_mean_score": macro,
        "candidate_minus_small_pp": gap,
        "gap_cluster_bootstrap_95_pp": interval,
        "bootstrap_seed": seed,
        "bootstrap_draws": draws,
        "native_small_full_credit": full_credit,
        "lost_native_small_full_credit": lost,
        "native_small_full_credit_retained": retained,
        "operational_near_target_point_estimate": gap >= -3 and retained is not None and retained >= 0.95,
        "near_target_is_exploratory": True,
        "single_cluster_tasks": [name for name, groups in tasks.items() if len(groups) == 1],
        "interval_limitation": "Conditional on sampled documents; tasks with one cluster have no estimated "
        "between-document uncertainty. A point-estimate pass is not a population guarantee.",
    }
