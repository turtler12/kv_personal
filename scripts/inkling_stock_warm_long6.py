"""Exact six original long questions after one synthetic warmup, stock Small TP8."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from scripts import inkling_stock_warm64 as common
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_quality import digest

ORDERS = [[0, 1, 2, 3, 4, 5], [3, 2, 5, 4, 1, 0], [4, 5, 0, 1, 2, 3]]
SCOPE = "stock-small-long6-synthetic-prewarm-balanced18-v1"
WINDOWS = (131072, 262144)
TASKS = ("niah_single_1", "vt", "fwe")
WARM_SHA = "dea1d0459864eefbab9c90f4f4b830dc5d2a2bad4427a8e5df2eb51e0f44d215"


def ordered_jobs(plan):
    jobs = {(j["declared_window"], j["source_task"]): j for j in plan["items"] if j["declared_window"] in WINDOWS}
    if len(jobs) != 6 or sum(j["declared_window"] in WINDOWS for j in plan["items"]) != 6:
        raise ValueError("need six unique original long questions")
    return [jobs[window, task] for task in TASKS for window in WINDOWS]


def freeze(bundle, baseline):
    plan = bundle["plan"]
    if (
        plan["plan_sha256"] != common.PLAN
        or digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != common.PLAN
    ):
        raise ValueError("foreign original long9 plan")
    jobs = ordered_jobs(plan)
    ids = [1000 + i % 113 for i in range(65000)]
    if digest(ids) != WARM_SHA:
        raise ValueError("synthetic warming law changed")
    for job in jobs:
        actual = job["boundary"]["input_ids"]
        if digest(actual) != job["boundary"]["input_ids_sha256"] or actual[:12] == ids[:12] or len(actual) + 1 > 262145:
            raise ValueError("original IDs or warmup separation changed")
    return dict(
        scope=SCOPE,
        original_plan_sha256=common.PLAN,
        jobs=jobs,
        warmup=dict(
            input_ids=ids,
            input_ids_sha256=WARM_SHA,
            token_count=65000,
            head_tokens=12,
            body_tokens=64924,
            tail_tokens=64,
            generator="[1000+i%113 for i in range(65000)]",
            benchmark_text_used=False,
            no_benchmark_prefix_overlap=True,
        ),
        orders=ORDERS,
        synthetic_warmup_requests=1,
        benchmark_timing_requests=18,
        output_tokens_each=1,
        batch_size=1,
        maximum_model_length=262145,
        prefix_caching=False,
        automatic_retry=False,
        baseline=baseline,
        startup_and_warmup_excluded_from_warmed_request_ratios=True,
        confirmation_release_authority=False,
        separate_declared_windows=list(WINDOWS),
        context_switches_are_part_of_warmed_schedule=True,
        original_fresh_process_release_gates_unchanged=True,
    )


def summarize(records, warmup, startup_seconds, predeclaration_sha):
    if len(records) != 18 or len({r["client_request_id"] for r in records}) != 18:
        raise ValueError("missing/repeated warmed stock requests")
    indexed = {(r["cycle"], r["position"]): r for r in records}
    if set(indexed) != {(c, p) for c in range(3) for p in range(6)}:
        raise ValueError("unbalanced actual schedule")
    initial = [indexed[0, i]["uid"] for i in range(6)]
    if len(set(initial)) != 6:
        raise ValueError("not six unique originals")
    for cycle, order in enumerate(ORDERS):
        if [indexed[cycle, p]["uid"] for p in range(6)] != [initial[i] for i in order]:
            raise ValueError("actual schedule differs from predeclaration")

    def stats(chosen):
        return dict(
            n=len(chosen),
            total_client_ttft_ms=sum(r["ttft_ms"] for r in chosen),
            median_client_ttft_ms=statistics.median(r["ttft_ms"] for r in chosen),
            median_engine_prefill_ms=statistics.median(r["metrics"]["engine_prefill_ms"] for r in chosen),
        )

    by_window = {
        str(window): stats([r for r in records if r["uid"] in {initial[i] for i in range(6) if i % 2 == n}])
        for n, window in enumerate(WINDOWS)
    }
    return dict(
        scope=SCOPE,
        n=18,
        unique_prompts=6,
        repeats_per_question=3,
        orders=ORDERS,
        predeclaration_sha256=predeclaration_sha,
        startup_seconds=startup_seconds,
        synthetic_warmup_requests=1,
        synthetic_warmup_ttft_ms=warmup["ttft_ms"],
        synthetic_warmup_request_ms=warmup["request_ms"],
        synthetic_warmup_engine_prefill_ms=warmup["metrics"]["engine_prefill_ms"],
        total_warmed_client_ttft_ms=sum(r["ttft_ms"] for r in records),
        by_window=by_window,
        by_uid={u: stats([r for r in records if r["uid"] == u]) for u in initial},
        prefix_caching=False,
        all_original_tokens_computed_each_request=True,
        previous_fresh_process_results_unchanged=True,
        confirmation_release_authority=False,
        no_quality_claim=True,
    )


def prepare_inputs(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    declaration = freeze(read(Path(config["baseline_root"]) / "runtime-only.json"), {})
    path = root / "input-predeclaration.json"
    if path.exists():
        if read(path) != declaration:
            raise ValueError("pre-query stock long6 inputs changed")
    else:
        save(path, declaration, exclusive=True)
    publish_file(path, config["archive"] + "/freeze/input-predeclaration.json")
    save(
        root / "input-freeze-verified.json",
        dict(readback_verified=True, input_predeclaration_sha256=sha(path), model_queries=0),
    )
    publish_file(root / "input-freeze-verified.json", config["archive"] + "/freeze/input-verified.json")


def wait_priority(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    while True:
        missing = []
        baseline = Path(config["baseline_root"]) / "stock-small/262144"
        for name in ("deployment.json", "summary.json", "launch.json"):
            if not (baseline / name).exists():
                missing.append(str(baseline / name))
        for item in config["priority_quality"]:
            path = Path(item["path"])
            if not path.exists():
                missing.append(str(path))
                continue
            record = read(path)
            if any(record.get(k) not in values for k, values in item["accepted"].items()):
                missing.append(str(path))
        if not missing:
            return
        save(
            root / "status.json",
            dict(stage="waiting_priority_quality_and_original256_stock", pending=missing, model_queries=0),
        )
        time.sleep(30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    config = read(a.config)
    try:
        prepare_inputs(config)
        wait_priority(config)
        common.run(config, build_freeze=freeze, summarize=summarize, window=262144, orders=ORDERS, scope=SCOPE)
    except BaseException as error:
        save(Path(config["output"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        raise


if __name__ == "__main__":
    main()
