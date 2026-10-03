"""Replay frozen scientific comparison and add missing nonqualification labels."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN_COMPARISON_SHA = "ca42f48c10c1f317442df818479cc723073f1daa4d6ff137bf14e8c2522ba369"
FROZEN_COMPARATOR_SHA = "bdd2ee9b1404f010cb20b0bd5dca9b849ecd61afaaf9b2998393fc78745aa00c"
PROTOCOL_SHA = "729ed6757ebba800e5c857896d81751f8191e0f3d05da64fad4e06eb3291e11b"


def main() -> None:
    spec = importlib.util.spec_from_file_location(
        "frozen_generalization_comparator", HERE / "compare_generalization.py"
    )
    assert spec is not None and spec.loader is not None
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    original_path = HERE / "comparison-v1.json"
    assert frozen.sha(original_path) == FROZEN_COMPARISON_SHA
    assert frozen.sha(HERE / "compare_generalization.py") == FROZEN_COMPARATOR_SHA
    original = json.loads(original_path.read_text())
    replay = frozen.compare(
        HERE / "retrieved-v1/gh200/run-v1",
        HERE / "protocol-gh200-v1.json",
        PROTOCOL_SHA,
    )
    assert replay == original, "frozen scientific comparison replay changed"
    for value in (replay, replay["decision"]):
        assert value["quality_certified"] is False
        assert value["promotion_allowed"] is False
        assert value["route_qualified"] is False
        for key in ("qualification_allowed", "winner_selected"):
            assert key not in value or value[key] is False
            value[key] = False
    replay["publication_repair"] = {
        "schema": "nonqualification-publication-repair/v1",
        "original_comparison": frozen.binding(original_path),
        "original_comparator": frozen.binding(HERE / "compare_generalization.py"),
        "repair": frozen.binding(Path(__file__)),
        "scientific_metrics_and_gates_unchanged": True,
        "frozen_comparison_replayed_exactly": True,
    }
    output = HERE / "comparison-repaired-v2.json"
    with output.open("x") as stream:
        json.dump(replay, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "sha256": frozen.sha(output)}))


if __name__ == "__main__":
    main()
