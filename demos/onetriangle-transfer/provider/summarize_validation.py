"""Summarize retained raw requests without dropping cold trials or failures."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics


def distribution(values):
    ordered = sorted(values)
    return {
        "n": len(values),
        "median_ms": statistics.median(values),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    quality = json.loads((args.evidence / "quality.json").read_text())
    latency = json.loads((args.evidence / "latency.json").read_text())["requests"]
    failures = json.loads((args.evidence / "failure.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    for row in latency:
        groups[(row["requested_context_tokens"], row["max_tokens"])][
            row["mode"]
        ].append(row)
    grouped = []
    for (length, cap), arms in sorted(groups.items()):
        summaries = {
            mode: distribution([row["http_ms"] for row in rows])
            for mode, rows in arms.items()
        }
        item = {
            "requested_context_tokens": length,
            "max_tokens": cap,
            "arms": summaries,
            "ratio_of_median_native_to_mapped": summaries["normal"]["median_ms"]
            / summaries["onetriangle"]["median_ms"],
            "actual_context_token_counts": sorted(
                {
                    row["response"]["onetriangle"]["context_tokens"]
                    for rows in arms.values()
                    for row in rows
                }
            ),
        }
        if cap == 32:
            item["correct"] = {
                mode: sum(row["correct"] for row in rows) for mode, rows in arms.items()
            }
        item["mapped_median_stages_ms"] = {
            key: statistics.median(
                row["response"]["onetriangle"][key] for row in arms["onetriangle"]
            )
            for key in (
                "source_prefill_ms",
                "map_ms",
                "publish_ms",
                "decoder_request_ms",
            )
        }
        grouped.append(item)
    rows = quality["requests"] + latency
    imports = re.findall(
        r"ONETRIANGLE_IMPORT request=\S+ cache=\S+ rank=0 tokens=(\d+) layers=(\d+) ms=([\d.]+)",
        (args.evidence / "decoder.log").read_text(),
    )
    report = {
        "hardware": "Two H100 80GB GPUs, same host, CUDA IPC; source GPU 0, target GPU 3, TP 1",
        "runtime": "Qwen3-8B V4 mapper to pinned BF16 Qwen3-32B, vLLM 0.31.0 eager, one request at a time",
        "quality": {
            "cases_per_mode": quality["cases_per_mode"],
            "correct": quality["correct"],
            "quality_smoke_pass": quality["quality_smoke_pass"],
            "latency": {
                mode: distribution(
                    [
                        row["http_ms"]
                        for row in quality["requests"]
                        if row["mode"] == mode
                    ]
                )
                for mode in ("normal", "onetriangle")
            },
        },
        "long_context": grouped,
        "failure_checks_passed": failures["passed"],
        "http_requests": len(rows),
        "http_200": sum(row["status"] == 200 for row in rows),
        "all_mapped_source_only": all(
            row["response"]["onetriangle"]["target_weights_loaded"] is False
            for row in rows
            if row["mode"] == "onetriangle"
        ),
        "logged_successful_imports_including_synthetic_replay_control": len(imports),
        "all_imports_have_64_layers": all(
            int(layers) == 64 for _, layers, _ in imports
        ),
        "limitations": [
            "Fixed synthetic operational QA, not general chat or legal-domain certification",
            "Long-context trials use four documents with neutral padding, three repetitions per condition",
            "All timing trials retained; one-token requests measure complete HTTP one-token latency, not streamed TTFT",
            "No batching, concurrency, sustained throughput, billing or Baseten deployment measurements",
            "Native controls use the same target GPU/runtime while the source GPU is idle; a native-only service can use one GPU",
            "Both decoder arms use eager mode; these are not comparisons against a tuned provider-managed engine",
        ],
    }
    (args.evidence / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
