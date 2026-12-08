"""Join18 genuine warmed long6 clocks, preserving cold release gates and length groups."""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from scripts.inkling_confirmation_linked import long_verdict, rows, verified_directory
from scripts.inkling_confirmation_run import R2, publish_file, read, save, sha
from scripts.inkling_quality import digest
from scripts.inkling_stock_warm_long6 import ORDERS, WINDOWS, ordered_jobs
from scripts.inkling_warm_comparison import break_even, compare, members


def length_reports(pairs, warmup, startup):
    if len(pairs) != 18 or len({(r["cycle"], r["position"]) for r in pairs}) != 18:
        raise ValueError("need18 unique actual timing pairs")
    output = {}
    for window in WINDOWS:
        chosen = [p for p in pairs if p["declared_window"] == window]
        if (
            len(chosen) != 9
            or len({r["uid"] for r in chosen}) != 3
            or any(sum(r["uid"] == u for r in chosen) != 3 for u in {r["uid"] for r in chosen})
        ):
            raise ValueError("each length requires3questions by3cycles")
        native = sum(p["native_client_ttft_ms"] for p in chosen)
        candidate = sum(p["candidate_client_ttft_ms"] for p in chosen)
        output[str(window)] = dict(
            n_timing_pairs=9,
            unique_original_questions=3,
            repeats_per_question=3,
            total_native_ms=native,
            total_candidate_ms=candidate,
            native_over_candidate_total=native / candidate,
            median_paired_ratio=statistics.median(r["native_over_candidate"] for r in chosen),
            by_cycle=[
                dict(
                    cycle=c,
                    native_over_candidate=sum(p["native_client_ttft_ms"] for p in chosen if p["cycle"] == c)
                    / sum(p["candidate_client_ttft_ms"] for p in chosen if p["cycle"] == c),
                )
                for c in range(3)
            ],
            break_even_warmup_only=break_even(native / 9, candidate / 9, warmup["native_ms"], warmup["candidate_ms"]),
            break_even_startup_and_warmup=break_even(
                native / 9,
                candidate / 9,
                startup["native_container_start_to_first_warmup_ms"] + warmup["native_ms"],
                startup["candidate_launch_to_first_warmup_ms"] + warmup["candidate_ms"],
            ),
            overhead_projection="Full one-time warmup/startup charged to this length alone; separate projections, not additive costs.",
            uncertainty="Three fixed questions repeated three times; not nine independent quality examples.",
        )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "candidate", "cold-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    while not all((r / "verified.json").exists() for r in (a.stock, a.candidate)):
        save(a.output / "status.json", dict(stage="waiting_both_verified_long6_warmed_runs", new_model_queries=0))
        time.sleep(30)
    sm, sr = members(a.stock)
    cm, cr = members(a.candidate, True)
    cold_pins = cm["quality-gate.json"]["prior_quality_receipts"]
    if set(cold_pins) != {str(w) for w in WINDOWS}:
        raise ValueError("missing both original cold receipts")
    cold = {}
    for window in WINDOWS:
        directory = a.cold_root / str(window)
        verified_directory(directory, cold_pins[str(window)])
        cold[str(window)] = long_verdict(
            read(directory / "quality/summary.json"), rows(directory / "quality/paired.jsonl"), window
        )
    plan = cm["runtime-only.json"]["plan"]
    if digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]:
        raise ValueError("original benchmark plan changed")
    jobs = ordered_jobs(plan)
    if set(cm["runtime-only.json"]["freeze"]) != {j["uid"] for j in jobs}:
        raise ValueError("warm runtime changed frozen population")
    result, pairs = compare(
        sm, cm, selected_jobs=jobs, orders=ORDERS, profile_window=262144, previous_qa=None, require_dispatch=True
    )
    result["by_window"] = length_reports(pairs, result["warmup"], result["startup"])
    result["prior_cold_qualification"] = cold
    result["prior_cold_quality_receipt_sha256"] = cold_pins
    result["cold_release_gates_unchanged"] = True
    result["warming_shape_caveat"] = (
        "One65000-token synthetic prompt warms kernels; larger shapes may still compile during measured requests. Every request is retained."
    )
    result["original256_stock_triplet_ms"] = result.pop("old_zero_warm_native_triplet_ms")
    result.pop("prior_quality_receipt_sha256")
    save(a.output / "summary.json", result)
    save(a.output / "pairs.json", pairs)
    save(
        a.output / "source-receipts.json",
        dict(
            stock=sr,
            candidate=cr,
            stock_sha256=sha(a.stock / "verified.json"),
            candidate_sha256=sha(a.candidate / "verified.json"),
            script_sha256=sha(Path(__file__)),
            cold_receipts=cold_pins,
        ),
    )
    target = R2 + "/latency/linked-versus-stock-warmed-long6"
    names = ["summary.json", "pairs.json", "source-receipts.json"]
    for name in names:
        publish_file(a.output / name, target + "/" + name)
    save(
        a.output / "verified.json",
        dict(readback_verified=True, files={n: sha(a.output / n) for n in names}, confirmation_release_authority=False),
    )
    publish_file(a.output / "verified.json", target + "/verified.json")
    save(
        a.output / "status.json",
        dict(stage="complete", receipt=target + "/verified.json", receipt_sha256=sha(a.output / "verified.json")),
    )


if __name__ == "__main__":
    main()
