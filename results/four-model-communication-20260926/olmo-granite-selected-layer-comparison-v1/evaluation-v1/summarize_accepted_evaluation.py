"""Apply the already frozen comparator to independently accepted measurements."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
COMPARATOR_SHA = "8acb401e35c1d2cfa16770a72a232abdb8ecc908ef0c8adcc134e4160aeb9854"
LABELS = ("normalized_depth", "primary_monotone")
FLAGS = ("quality_certified", "qualification_allowed", "route_qualified", "promotion_allowed", "winner_selected")


def binding(path):
    assert path.is_file() and not path.is_symlink(), path
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def matches(left, right):
    return left.get("bytes") == right["bytes"] and left.get("sha256") == right["sha256"]


def main():
    output = ROOT / "comparison-v1.json"
    if output.exists():
        raise FileExistsError(output)
    config_path = ROOT / "protocol-h100-v1.json"
    acceptance_path = ROOT / "evaluation-independent-acceptance-v1.json"
    physical_path = ROOT / "evaluation-physical-closure-v1.json"
    result_path = ROOT / "retrieved-evaluation-v1/run-v1/result.json"
    comparator_path = ROOT / "compare_selected_layers.py"
    config, acceptance, physical, result = [json.loads(p.read_text()) for p in (config_path, acceptance_path, physical_path, result_path)]
    assert acceptance["schema"] == "olmo-granite-selected-layer-comparison-evaluation-independent-acceptance/v1"
    assert acceptance["verdict"] == "ACCEPT_VALID_SELECTED_LAYER_COMPARISON_EVALUATION"
    assert acceptance["approved"] is True
    assert acceptance["config_sha256"] == binding(config_path)["sha256"]
    assert matches(acceptance["result"], binding(result_path))
    assert matches(acceptance["physical_closure"], binding(physical_path))
    assert matches(physical["result"], binding(result_path))
    assert matches(physical["config"], binding(config_path))
    assert physical["verdict"] == "PASS_SELECTED_LAYER_COMPARISON_EVALUATION_PHYSICAL_CLOSURE"
    assert physical["prehash_metadata_validated"] is True and physical["strict_zero_cleanup"] is True
    assert physical["source_files_statted"] == physical["new_native_reference_files_rehashed"] == 64
    assert physical["checkpoint_files_statted"] == 4
    assert physical["historical_source_files_rehashed"] == physical["historical_checkpoint_files_rehashed"] == 0
    assert result["config_sha256"] == acceptance["config_sha256"]
    assert result["evaluation_rows"] == 128 and result["training_performed"] is False
    assert all(item[key] is False for item in (acceptance, physical, result) for key in FLAGS)
    assert binding(comparator_path)["sha256"] == COMPARATOR_SHA == config["comparator"]["sha256"]
    data_path = ROOT / "upload-v1/fresh_dev_cases.json"
    assert matches(config["fresh_dev_cases"], binding(data_path))
    cases = json.loads(data_path.read_text())["cases"]
    rows, evidence = {}, {}
    for label in LABELS:
        relative = f"run-v1/evaluation/{label}-measurements.jsonl"
        path = ROOT / "retrieved-evaluation-v1" / relative
        evidence[label] = binding(path)
        assert matches(physical["files"][relative], evidence[label])
        assert matches(result["evaluations"][label]["measurements"], evidence[label])
        rows[label] = [json.loads(line) for line in path.read_text().splitlines() if line]
        assert len(rows[label]) == len(cases) == 64
        for row, case in zip(rows[label], cases, strict=True):
            assert row["case_id"] == case["id"] and row["article_sha256"] == case["article_sha256"]
            assert row["bucket"] == case["prefix_bucket"] and row["parity"]["passed"] is True
            assert row["candidate_mapping"] == row["seeded_control_mapping"] == label
            assert all(row[key] is False for key in FLAGS)
    spec = importlib.util.spec_from_file_location("frozen_selected_layer_comparator", comparator_path)
    assert spec and spec.loader
    comparator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparator)
    summary = comparator.summarize(rows)
    summary["evidence"] = {
        "acceptance": binding(acceptance_path), "config": binding(config_path),
        "physical_closure": binding(physical_path), "result": binding(result_path),
        "measurements": evidence, "comparator": binding(comparator_path),
        "postprocessor": binding(Path(__file__)),
    }
    with output.open("x") as stream:
        json.dump(summary, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"classification": summary["classification"], "buckets": summary["buckets"]}, sort_keys=True))


if __name__ == "__main__":
    main()
