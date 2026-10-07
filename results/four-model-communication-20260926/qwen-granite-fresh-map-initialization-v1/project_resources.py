"""CPU-only, metadata-derived resource bounds for the initialization screen."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
GIB = 1024**3


def read(path: Path, expected: str | None = None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"metadata binding changed: {path}")
    return json.loads(raw), {
        "path": str(path.resolve()),
        "bytes": len(raw),
        "sha256": digest,
    }


def project():
    prior, prior_binding = read(
        BASE
        / "qwen-granite-input-normalization-diagnostic-v1/resource-projection-v2.json",
        "1559b62583cdcbb96745e53d41d13d6474134715cb705f367434fda20f2881f8",
    )
    captures, captures_binding = read(
        ROOT / "initialization-capture-prerequisite-candidate-v1.json",
        "323401ec0a5d2776401915371210a86b019949317ff3f075cba76957234121bb",
    )
    report, report_binding = read(
        BASE
        / "qwen-granite-adapter-fit-map-retry-v1/retrieved-v1/run-v1/initialization/report.json",
        "d53bc82550d08a93e0bc54ec580095f7576ead1b5c8080bbf82c9d6fd76805a1",
    )
    acceptance, acceptance_binding = read(
        BASE
        / "qwen-granite-input-normalization-diagnostic-v1/python310-retry-v1/diagnostic-independent-acceptance-v1.json",
        "cc64eafa741c44b57577fc8cb32443ba417b1e8a2440cce80f9d4e5413ecbf5f",
    )
    assert acceptance["accepted"] is True
    pairs = captures["pairs"]
    assert len(pairs) == 16
    tokens = sum(pair["target"]["shape"][1] for pair in pairs)
    sampled = sum(min(1024, pair["target"]["shape"][1]) for pair in pairs)
    raw_storage = sum(
        pair[kind]["bytes"] for pair in pairs for kind in ("source", "target")
    )
    aligned_storage = 36 * tokens * 2048 * 4
    # The initializer runs before the target model is loaded; do not add its
    # temporary GPU allocations to the later model-scoring peak.
    init_gpu = 4 * sampled * (256 + 2048) * 8 + 4 * 256 * (256 + 2048) * 8 + 2 * GIB
    cpu_feature_working = 4 * sampled * (4096 + 2048 + 256) * 4
    rss = (
        prior["projected_process_rss_bytes"]
        + raw_storage
        + aligned_storage
        + cpu_feature_working
    )
    # Retain the prior conservative three-arm prediction for this two-arm run.
    process_gpu = max(prior["projected_process_gpu_bytes"], init_gpu)
    allocated = max(prior["projected_allocated_bytes"], init_gpu)
    assert process_gpu < 43 * GIB and allocated < 44 * GIB and rss < 64 * GIB
    return {
        "schema": "qwen-granite-fresh-initialization-screen-resource-projection/v1",
        "inputs": {
            "prior_projection": prior_binding,
            "initialization_capture_metadata": captures_binding,
            "historical_initialization_report": report_binding,
            "normalization_acceptance": acceptance_binding,
        },
        "phase_order_required": [
            "CPU captures and adapters; CUDA FP64 ridge solve only",
            "Release all initialization captures and temporary tensors; strict-zero CUDA barrier",
            "Load frozen Granite; score two initialized arms",
        ],
        "initialization_pairs": 16,
        "sampled_rows_per_layer": sampled,
        "raw_initialization_capture_bytes": raw_storage,
        "aligned_source_capture_bytes": aligned_storage,
        "initialization_gpu_envelope_bytes": init_gpu,
        "projected_process_gpu_bytes": process_gpu,
        "projected_allocated_bytes": allocated,
        "projected_reserved_bytes": max(prior["projected_reserved_bytes"], init_gpu),
        "projected_process_rss_bytes": rss,
        "allocator_limit_bytes": 44 * GIB,
        "process_gpu_limit_bytes": 43 * GIB,
        "process_rss_limit_bytes": 64 * GIB,
        "host_available_floor_bytes": 64 * GIB,
        "disk_reserve_bytes": 30 * GIB,
        "historical_one_arm_initialization_seconds": report["timings"][
            "initialization_seconds"
        ],
        "historical_three_arm_screen_seconds": acceptance["lifecycle"]["finished_unix"]
        - acceptance["lifecycle"]["started_unix"],
        "outer_timeout_seconds": 600,
        "inner_timeout_seconds": 480,
        "timeout_rationale": "Prior three-arm screen 183.944s plus twice historical initialization 8.697s fits within 480s; actual two-arm scoring uses fewer arm executions. Deadlines fixed before execution.",
        "producer_metadata_limit_bytes": 10 * 1024 * 1024,
        "new_tensor_files_written": 0,
        "historical_tensor_files_hashed": 0,
        "planning_estimate_only_runtime_caps_enforced": True,
        "gpu_used": False,
        "tensor_values_read": False,
        **{
            key: False
            for key in (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            )
        },
    }


if __name__ == "__main__":
    result = project()
    with (ROOT / "resource-projection-v1.json").open("x") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
