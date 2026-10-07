"""CPU-only shape projection; never opens a tensor or contacts a server."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
D = ROOT.parent / "qwen-granite-cache-error-decomposition-v1"
GiB = 1 << 30


def bound(path: Path, sha: str) -> tuple[dict, dict]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("accepted projection metadata changed")
    return json.loads(raw), {"path": str(path), "bytes": len(raw), "sha256": sha}


def main() -> None:
    selection, selection_binding = bound(
        ROOT / "selection-v1.json",
        "eaba567368f9e483433f78741a4dedbf922afd04afc607e45620b61612dd4eed",
    )
    collected, reference_binding = bound(
        D / "collection-v1.stdout",
        "647107313accbffcaa634d1c1ea928eb50443299f3d1a3f3410bf5b9a7957187",
    )
    records = {r["name"]: r for r in collected["metadata"]["files"]}
    resource_raw = base64.b64decode(
        records["run-v1/resources.jsonl"]["raw_base64"], validate=True
    )
    if (
        hashlib.sha256(resource_raw).hexdigest()
        != "76742d4bfe9c3aa4ae3b0f5a553a2a5f6e36fa12e9b9e3f8d0748f6d1a936d47"
    ):
        raise ValueError("accepted resource records changed")
    resources = [json.loads(line) for line in resource_raw.splitlines()]
    calibration = selection["calibration"]["cases"]
    cases = calibration + selection["measurement"]["cases"]
    sources = selection["calibration"]["records"] + selection["measurement"]["records"]
    target_lengths = [
        c["render_checks"]["granite"]["prefix_ids"]["count"] for c in cases
    ]
    if any(r["shape"][0] != 36 or r["shape"][2] != 2048 for r in sources):
        raise ValueError("source dimensions changed")
    sampled_rows = sum(min(512, t) for t in target_lengths[:32])
    aligned_calibration = sum(target_lengths[:32]) * 36 * 2048 * 4
    max_target, max_source = max(target_lengths), max(r["shape"][1] for r in sources)
    native_content = 40 * max_target * 2048 * 4
    source_content = 36 * max_source * 2048 * 4
    layer_features = sampled_rows * 4096 * 4
    state_bytes = 278_287_737
    # Explicitly conservative vocabulary envelope, enforced before model forward.
    full_logits = (max_target + 65) * 262_144 * 4
    extra_gpu = (
        full_logits
        + 3 * state_bytes
        + 3 * native_content
        + 40 * max(max_source, max_target) * 4096 * 4
        + 2 * GiB
    )
    base_allocated = max(r["peak_allocated_bytes"] for r in resources)
    base_reserved = max(r["peak_reserved_bytes"] for r in resources)
    base_process = max(
        max(r["own_bytes"] for r in resources), base_reserved + 2 * GiB
    )  # Sampled NVML may miss a transient peak; include reserved high-water + context.
    base_rss = max(r["host_memory"]["process_rss_bytes"] for r in resources)
    cpu_projection = (
        base_rss
        + aligned_calibration
        + 5 * state_bytes
        + 4 * layer_features
        + source_content
        + 2 * 36 * max_target * 2048 * 4
        + 8 * GiB
    )
    output = {
        "schema": "qwen-granite-input-normalization-resource-projection/v1",
        "inputs": {
            "selection": selection_binding,
            "accepted_d_collection": reference_binding,
        },
        "shapes": {
            "calibration_cases": 32,
            "measurement_cases": 32,
            "arms": 3,
            "calibration_aligned_tokens": sum(target_lengths[:32]),
            "calibration_sampled_rows": sampled_rows,
            "max_target_prefix_tokens": max_target,
            "max_source_prefix_tokens": max_source,
            "target_vocab_upper_bound": 262144,
        },
        "calibration_aligned_storage_bytes": aligned_calibration,
        "one_layer_feature_bytes": layer_features,
        "one_native_content_bytes": native_content,
        "one_source_content_bytes": source_content,
        "full_logits_upper_bytes": full_logits,
        "added_gpu_envelope_bytes": extra_gpu,
        "projected_allocated_bytes": base_allocated + extra_gpu,
        "projected_reserved_bytes": base_reserved + extra_gpu,
        "projected_process_gpu_bytes": base_process + extra_gpu,
        "projected_process_rss_bytes": cpu_projection,
        "allocator_limit_bytes": 44 * GiB,
        "process_gpu_limit_bytes": 43 * GiB,
        "process_rss_limit_bytes": 64 * GiB,
        "producer_metadata_limit_bytes": 10 * 1024 * 1024,
        "inner_timeout_seconds": 480,
        "outer_timeout_seconds": 600,
        "planning_estimate_only_runtime_caps_enforced": True,
        "tensor_values_read": False,
        "gpu_used": False,
        **dict.fromkeys(
            (
                "quality_certified",
                "qualification_allowed",
                "route_qualified",
                "promotion_allowed",
                "winner_selected",
            ),
            False,
        ),
    }
    if (
        output["projected_reserved_bytes"] >= output["allocator_limit_bytes"]
        or output["projected_process_gpu_bytes"] >= output["process_gpu_limit_bytes"]
        or output["projected_process_rss_bytes"] >= output["process_rss_limit_bytes"]
    ):
        raise ValueError("fixed resource envelope does not fit")
    raw = (
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    path = ROOT / "resource-projection-v2.json"
    with path.open("xb") as stream:
        stream.write(raw)
    print(
        json.dumps(
            {
                "path": str(path),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "projected_gpu": output["projected_process_gpu_bytes"],
                "projected_rss": cpu_projection,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
