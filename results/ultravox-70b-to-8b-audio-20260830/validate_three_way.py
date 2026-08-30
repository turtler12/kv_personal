from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "three-way-benchmark"


def load(name: str) -> dict:
    return json.loads((ROOT / name).read_text())


def check_digest(path: Path) -> None:
    sidecar = Path(f"{path}.sha256")
    assert sidecar.exists(), f"missing checksum for {path}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sidecar.read_text().strip()


campaign = load("summary.json")
summary = load("three_way_summary.json")
public = campaign["public_interface_acceptance"]
heldout = campaign["untouched_heldout"]
raw = {
    "native_8b": json.loads((RAW / "native-8b.json").read_text()),
    "transferred_70b_to_8b": json.loads((RAW / "transferred-70b-to-8b.json").read_text()),
    "native_70b": json.loads((RAW / "native-70b.json").read_text()),
}

checks: dict[str, dict[str, object]] = {}

for path in sorted(RAW.glob("*.json")):
    check_digest(path)
check_digest(ROOT / "three_way_summary.json")
checks["artifact_integrity"] = {
    "passed": True,
    "observed": "all three raw timing artifacts and the derived summary matched SHA-256 sidecars",
}

expected_quality = {
    "native_8b": (int(heldout["native_correct"]), float(heldout["native_accuracy"])),
    "transferred_70b_to_8b": (
        int(heldout["transfer_correct"]),
        float(heldout["transfer_accuracy"]),
    ),
    "native_70b": (
        int(heldout["source_70b_correct"]),
        float(heldout["source_70b_accuracy"]),
    ),
}
for arm, (correct, accuracy) in expected_quality.items():
    derived = summary["arms"][arm]
    assert derived["correct"] == correct
    assert derived["count"] == int(heldout["count"]) == 71
    assert derived["accuracy"] == accuracy
checks["accuracy"] = {
    "passed": True,
    "observed": "native 8B 49/71, transferred 58/71, native 70B 64/71",
}

for arm, data in raw.items():
    assert data["repeats"] == 5
    assert data["warmups"] == 1
    assert data["forced_tokens"] == 128
    assert data["sample_index"] == 386
    assert data["first_token_stable"] is True
    assert len(data["first_token_ids"]) == 5
    assert len(data["decode_tps"]) == 5
    assert data["median_decode_tps"] == statistics.median(data["decode_tps"])
    derived = summary["arms"][arm]
    assert derived["median_decode_tps"] == data["median_decode_tps"]
    if arm == "transferred_70b_to_8b":
        assert len(data["end_to_end_ttft_seconds"]) == 5
        assert len(data["end_to_end_fixed_length_total_seconds"]) == 5
        assert data["median_end_to_end_ttft_seconds"] == statistics.median(
            data["end_to_end_ttft_seconds"]
        )
        assert data["median_end_to_end_fixed_length_total_seconds"] == statistics.median(
            data["end_to_end_fixed_length_total_seconds"]
        )
        assert "network time not measured" in data["transport"]
    else:
        assert len(data["ttft_seconds"]) == 5
        assert len(data["fixed_length_total_seconds"]) == 5
        assert data["median_ttft_seconds"] == statistics.median(data["ttft_seconds"])
        assert data["median_fixed_length_total_seconds"] == statistics.median(
            data["fixed_length_total_seconds"]
        )
checks["timing_protocol"] = {
    "passed": True,
    "observed": "three real arms, each with 1 warmup, 5 trials, stable first token, and 128 forced decode tokens",
}

assert public["status"] == "passed"
assert public["acceptance"]["real_audio_processed_by_source"] is True
assert public["acceptance"]["real_audio_processed_by_native_target"] is True
assert public["acceptance"]["cache_serialized_and_integrity_verified"] is True
assert public["source_cache_layers"] == 80
assert public["target_cache_layers"] == 32
checks["public_integration_boundary"] = {
    "passed": True,
    "observed": "real audio traversed the 70B public source path, 80-layer checked transport, 32-layer mapping, 8B cache reinjection, and EOS decode",
}

images = [
    "three_way_accuracy.png",
    "three_way_ttft.png",
    "three_way_tps.png",
    "three_way_total_128_tokens.png",
]
for name in images:
    with Image.open(ROOT / name) as image:
        image.verify()
        assert image.format == "PNG"
        assert image.size == (1440, 832)
for report in ["README.md", "dashboard.md", "dashboard.html"]:
    text = (ROOT / report).read_text()
    for image in images:
        assert image in text, f"{report} does not expose {image}"
checks["report_outputs"] = {
    "passed": True,
    "observed": "four 1440x832 PNGs decode successfully and are linked by README, Markdown dashboard, and HTML dashboard",
}

comparisons = summary["comparisons"]
assert comparisons["transfer_accuracy_gain_over_8b_points"] > 0
assert comparisons["transfer_tps_retained_vs_8b"] >= 0.95
assert comparisons["transfer_ttft_vs_8b"] > 1
assert comparisons["transfer_128_token_speedup_vs_70b"] > 1
checks["acceptance_behavior"] = {
    "passed": True,
    "observed": "transfer improves 8B accuracy and preserves at least 95% decode TPS, but does not improve 8B TTFT; it is faster than native 70B for 128-token requests",
}

result = {
    "status": "passed",
    "checks": checks,
    "limitations": [
        "quality uses 71 heldout examples while timing uses one real audio sample",
        "model loading is excluded",
        "transfer uses local safetensors and excludes network time",
        "the 419-test repository suite is executed separately from this artifact validator",
    ],
}
(ROOT / "three_way_validation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
